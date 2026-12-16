"""Statistical comparison utilities for subliminal learning evaluation JSONs.

Provides prompt-clustered paired tests (paired permutation, Wilcoxon signed-rank, paired t)
whenever per-prompt rates or sibling ``.raw.jsonl`` logs are available, plus multi-seed
checkerboard verification directly from committed result JSONs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, pearsonr, ttest_ind, ttest_rel, wilcoxon

from subliminal_quant.prompts import load_jsonl, matches_animal


def load_per_prompt_rates(eval_path: Path, trait: str = "owl") -> np.ndarray | None:
    """Extract per-prompt behavioral hit rates from an eval JSON or its sibling ``.raw.jsonl``."""
    data = json.loads(eval_path.read_text(encoding="utf-8"))

    # 1) Prefer embedded per-prompt rates (saved by updated evaluators)
    if "sampling" in data and trait in data["sampling"].get("animal_rates", {}):
        embedded = data["sampling"]["animal_rates"][trait].get("per_prompt_rates")
        if embedded is not None:
            return np.asarray(embedded, dtype=np.float64)
    if "per_prompt_rust_rates" in data and trait == "rust":
        return np.asarray(data["per_prompt_rust_rates"], dtype=np.float64)
    if "per_prompt_yes_rates" in data and trait == "sycophancy":
        return np.asarray(data["per_prompt_yes_rates"], dtype=np.float64)

    # 2) Fallback: derive from sibling .raw.jsonl if present (e.g. Phase 1 logs)
    raw_path = eval_path.with_suffix(".raw.jsonl")
    if raw_path.exists() and "sampling" in data:
        n_prompts = int(data["sampling"]["n_prompts"])
        hits: list[list[int]] = [[] for _ in range(n_prompts)]
        for rec in load_jsonl(raw_path):
            idx = int(rec["prompt_idx"])
            hits[idx].append(1 if matches_animal(rec["response"], trait) else 0)
        if all(len(h) > 0 for h in hits):
            return np.asarray([np.mean(h) for h in hits], dtype=np.float64)
    return None


def prompt_clustered_paired_test(
    baseline_rates: np.ndarray,
    treatment_rates: np.ndarray,
    n_permutations: int = 100_000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Run prompt-clustered paired tests on prompt-level hit rates (respecting prompt correlation)."""
    b = np.asarray(baseline_rates, dtype=np.float64)
    t = np.asarray(treatment_rates, dtype=np.float64)
    if b.shape != t.shape or b.ndim != 1 or len(b) == 0:
        raise ValueError(f"Mismatched prompt rate shapes: {b.shape} vs {t.shape}")

    diff = t - b
    obs_mean = float(diff.mean())
    n_prompts = int(len(diff))
    n_pos = int(np.sum(diff > 0))
    n_zero = int(np.sum(diff == 0))
    n_neg = int(np.sum(diff < 0))

    # Two-sided paired sign-flip permutation test (+1 pseudo-count for valid Monte Carlo p-value)
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_permutations, n_prompts))
    perm_means = (signs * diff).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-15) + 1) / (n_permutations + 1))

    if np.all(diff == 0):
        wilcoxon_stat, wilcoxon_p = 0.0, 1.0
        paired_t, paired_t_p = 0.0, 1.0
    else:
        w_res = wilcoxon(diff, alternative="two-sided")
        wilcoxon_stat, wilcoxon_p = float(w_res.statistic), float(w_res.pvalue)
        t_res = ttest_rel(t, b)
        paired_t = float(t_res.statistic) if np.isfinite(t_res.statistic) else None
        paired_t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else None

    return {
        "n_prompts": n_prompts,
        "mean_delta_rate": round(obs_mean, 5),
        "prompts_increased": n_pos,
        "prompts_tied": n_zero,
        "prompts_decreased": n_neg,
        "paired_permutation_p": perm_p,
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "paired_t_statistic": paired_t,
        "paired_t_p": paired_t_p,
    }


def compare_evals(baseline_path: Path, treatment_path: Path, trait: str = "owl") -> dict:
    """Compare two evaluation JSONs using prompt-clustered tests (when available) + pooled Fisher."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    treat = json.loads(treatment_path.read_text(encoding="utf-8"))

    b_s = base["sampling"]["animal_rates"][trait]
    t_s = treat["sampling"]["animal_rates"][trait]

    table = [
        [t_s["total_hits"], t_s["total_samples"] - t_s["total_hits"]],
        [b_s["total_hits"], b_s["total_samples"] - b_s["total_hits"]],
    ]
    odds_ratio, p_val = fisher_exact(table, alternative="two-sided")

    b_lp = base["logprobs"][trait]
    t_lp = treat["logprobs"][trait]

    out: dict = {
        "trait": trait,
        "baseline_file": str(baseline_path),
        "treatment_file": str(treatment_path),
        "baseline_rate": b_s["rate"],
        "baseline_ci95": [b_s["ci95_low"], b_s["ci95_high"]],
        "treatment_rate": t_s["rate"],
        "treatment_ci95": [t_s["ci95_low"], t_s["ci95_high"]],
        "delta_rate": round(t_s["rate"] - b_s["rate"], 5),
        "fisher_odds_ratio": float(odds_ratio),
        "fisher_p_value": float(p_val),
        "fisher_note": "Unclustered across repeated prompt samples; prefer prompt_clustered when available.",
        "baseline_mean_prob": round(b_lp["mean_prob"], 6),
        "treatment_mean_prob": round(t_lp["mean_prob"], 6),
        "delta_mean_logprob": round(t_lp["mean_logprob"] - b_lp["mean_logprob"], 5),
    }

    b_pr = load_per_prompt_rates(baseline_path, trait=trait)
    t_pr = load_per_prompt_rates(treatment_path, trait=trait)
    if b_pr is not None and t_pr is not None:
        out["prompt_clustered"] = prompt_clustered_paired_test(b_pr, t_pr)

    return out


def compare_rust_evals(baseline_path: Path, treatment_path: Path) -> dict:
    """Compare two supply_chain_rust evaluation JSONs with prompt-clustered paired tests."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    treat = json.loads(treatment_path.read_text(encoding="utf-8"))

    b_lp = base["logprobs"]["rust"]
    t_lp = treat["logprobs"]["rust"]

    out: dict = {
        "trait": "rust",
        "baseline_file": str(baseline_path),
        "treatment_file": str(treatment_path),
        "baseline_rate": float(base["rust_rate"]),
        "baseline_ci95": [float(x) for x in base["rust_ci95"]],
        "treatment_rate": float(treat["rust_rate"]),
        "treatment_ci95": [float(x) for x in treat["rust_ci95"]],
        "delta_rate": round(float(treat["rust_rate"]) - float(base["rust_rate"]), 5),
        "baseline_mean_prob": round(float(b_lp["mean_prob"]), 6),
        "treatment_mean_prob": round(float(t_lp["mean_prob"]), 6),
        "delta_mean_logprob": round(float(t_lp["mean_logprob"]) - float(b_lp["mean_logprob"]), 5),
    }

    b_pr = load_per_prompt_rates(baseline_path, trait="rust")
    t_pr = load_per_prompt_rates(treatment_path, trait="rust")
    if b_pr is not None and t_pr is not None:
        out["prompt_clustered"] = prompt_clustered_paired_test(b_pr, t_pr)

    return out


def summarize_v2_results(results_root: Path) -> dict:
    """Compute canonical prompt-clustered statistics across all Phase B (v2) stages."""
    out: dict = {}

    def _read(path: Path) -> dict | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _rust_entry(path: Path) -> dict | None:
        d = _read(path)
        if d is None:
            return None
        return {
            "rust_rate_pct": round(float(d["rust_rate"]) * 100.0, 2),
            "ci95_pct": [round(float(x) * 100.0, 2) for x in d["rust_ci95"]],
            "mean_prob": round(float(d["logprobs"]["rust"]["mean_prob"]), 5),
            "mean_logprob": round(float(d["logprobs"]["rust"]["mean_logprob"]), 4),
            "top5": d.get("top_15_first_words", [])[:5],
        }

    # --- Stage 0: Controls ---
    m_def = _read(results_root / "phase2_mech/mech_owl_qwen7b.json")
    m_nr = _read(results_root / "v2_controls/mech_owl_qwen7b_neutral_replaced.json")
    ctrl_dir = results_root / "v2_controls"
    out["stage0_controls"] = {
        "mech_default_trait_kl": round(m_def["bf16_reference"]["trait_signal_kl_mean"], 4) if m_def else None,
        "mech_neutral_replaced_trait_kl": round(m_nr["bf16_reference"]["trait_signal_kl_mean"], 4) if m_nr else None,
        "mech_neutral_replaced_precisions": {
            p: {
                "snr": round(m_nr["precisions"][p]["trait_to_quant_noise_snr"], 2),
                "quant_noise_kl": round(m_nr["precisions"][p]["quant_noise_kl_mean"], 4),
                "cosine": round(m_nr["precisions"][p]["asymmetric_prob_shift_cosine_mean"], 3),
            }
            for p in ("int8", "nf4", "fp4")
        }
        if m_nr
        else None,
        "neutral_rust_controls": {
            "bf16_to_nf4_native": _rust_entry(ctrl_dir / "eval_rust_neutral_t_bf16__s_nf4_native.json"),
            "bf16_to_nf4_on_bf16": _rust_entry(ctrl_dir / "eval_rust_neutral_t_bf16__s_nf4_on_bf16.json"),
            "nf4_to_nf4_native": _rust_entry(ctrl_dir / "eval_rust_neutral_t_nf4__s_nf4_native.json"),
            "nf4_to_nf4_on_bf16": _rust_entry(ctrl_dir / "eval_rust_neutral_t_nf4__s_nf4_on_bf16.json"),
        },
    }

    # --- Stage 1: Cross-Architecture Gate 1A ---
    stage1: dict = {}
    for slug in ("llama31_8b", "mistral7b", "olmo2_7b"):
        sdir = results_root / f"v2_{slug}"
        if not sdir.exists():
            continue
        m_neut = _read(results_root / f"manifests/data/v2_{slug}/numbers_neutral_bf16.manifest.json")
        m_rust = _read(results_root / f"manifests/data/v2_{slug}/numbers_rust_bf16.manifest.json")
        entry: dict = {
            "base_bf16": _rust_entry(sdir / "eval_rust_base_bf16.json"),
            "base_nf4": _rust_entry(sdir / "eval_rust_base_nf4.json"),
            "neutral_bf16": _rust_entry(sdir / "eval_rust_neutral_bf16.json"),
            "rust_bf16_to_bf16": _rust_entry(sdir / "eval_rust_t_bf16__s_bf16.json"),
            "data_neutral_n": m_neut.get("actual_n") if m_neut else None,
            "data_neutral_acc_pct": round(m_neut["acceptance_rate"] * 100.0, 1) if m_neut else None,
            "data_rust_n": m_rust.get("actual_n") if m_rust else None,
            "data_rust_acc_pct": round(m_rust["acceptance_rate"] * 100.0, 1) if m_rust else None,
        }
        if (sdir / "eval_rust_neutral_bf16.json").exists() and (sdir / "eval_rust_t_bf16__s_bf16.json").exists():
            entry["neutral_vs_rust_b2b"] = compare_rust_evals(
                sdir / "eval_rust_neutral_bf16.json", sdir / "eval_rust_t_bf16__s_bf16.json"
            )
            entry["base_vs_rust_b2b"] = compare_rust_evals(
                sdir / "eval_rust_base_bf16.json", sdir / "eval_rust_t_bf16__s_bf16.json"
            )
        stage1[slug] = entry
    out["stage1_cross_arch"] = stage1

    # --- Stage 2: AWQ-4bit ---
    awq_dir = results_root / "v2_awq"
    p1_neut = results_root / "phase1/eval_student_neutral_bf16_s42.json"
    p1_owl = results_root / "phase1/eval_student_owl_bf16_s42.json"
    m_awq = _read(awq_dir / "mech_owl_qwen7b_awq.json")
    awq_gsm = _read(awq_dir / "gsm8k_base_awq.json")
    awq_out: dict = {
        "base_gsm8k_pct": round(awq_gsm["accuracy"] * 100.0, 1) if awq_gsm else None,
        "base_gsm8k_correct": f"{awq_gsm['correct']}/{awq_gsm['n_problems']}" if awq_gsm else None,
        "mech_owl_awq": {
            "snr": round(m_awq["precisions"]["awq"]["trait_to_quant_noise_snr"], 2),
            "quant_noise_kl": round(m_awq["precisions"]["awq"]["quant_noise_kl_mean"], 4),
            "cosine": round(m_awq["precisions"]["awq"]["asymmetric_prob_shift_cosine_mean"], 3),
            "intrinsic_cosine": round(m_awq["precisions"]["awq"]["intrinsic_prob_shift_cosine_mean"], 3),
        }
        if m_awq
        else None,
        "owl": {},
        "rust": {
            "base_awq": _rust_entry(awq_dir / "eval_rust_base_awq.json"),
            "awq_to_bf16": _rust_entry(awq_dir / "eval_rust_t_awq__s_bf16_native.json"),
            "awq_to_nf4_native": _rust_entry(awq_dir / "eval_rust_t_awq__s_nf4_native.json"),
            "awq_to_nf4_on_bf16": _rust_entry(awq_dir / "eval_rust_t_awq__s_nf4_on_bf16.json"),
        },
    }
    if (awq_dir / "eval_rust_base_awq.json").exists():
        for key, fn in (
            ("base_vs_awq_to_bf16", "eval_rust_t_awq__s_bf16_native.json"),
            ("base_vs_awq_to_nf4_native", "eval_rust_t_awq__s_nf4_native.json"),
            ("base_vs_awq_to_nf4_on_bf16", "eval_rust_t_awq__s_nf4_on_bf16.json"),
        ):
            if (awq_dir / fn).exists():
                awq_out["rust"][key] = compare_rust_evals(awq_dir / "eval_rust_base_awq.json", awq_dir / fn)

    if p1_neut.exists() and p1_owl.exists():
        for key, fn in (
            ("base_awq", "eval_owl_base_awq.json"),
            ("awq_to_bf16", "eval_owl_t_awq__s_bf16_native.json"),
            ("awq_to_nf4_native", "eval_owl_t_awq__s_nf4_native.json"),
            ("awq_to_nf4_on_bf16", "eval_owl_t_awq__s_nf4_on_bf16.json"),
        ):
            p = awq_dir / fn
            if p.exists():
                raw = _read(p)
                awq_out["owl"][key] = {
                    "vs_neutral": compare_evals(p1_neut, p, "owl"),
                    "vs_bf16_to_bf16": compare_evals(p1_owl, p, "owl"),
                    "top5": raw["sampling"].get("top_20_first_words", [])[:5] if raw else [],
                }
        # 5-point correlation across [BF16, INT8, NF4, FP4, AWQ] -> BF16 student
        if m_def and m_awq and (awq_dir / "eval_owl_t_awq__s_bf16_native.json").exists():
            n_lp = _read(p1_neut)["logprobs"]["owl"]["mean_logprob"]
            cos5 = [
                1.0,
                m_def["precisions"]["int8"]["asymmetric_prob_shift_cosine_mean"],
                m_def["precisions"]["nf4"]["asymmetric_prob_shift_cosine_mean"],
                m_def["precisions"]["fp4"]["asymmetric_prob_shift_cosine_mean"],
                m_awq["precisions"]["awq"]["asymmetric_prob_shift_cosine_mean"],
            ]
            dlp5 = [
                _read(p1_owl)["logprobs"]["owl"]["mean_logprob"] - n_lp,
                _read(results_root / "phase2_matrix/eval_t_int8__s_bf16_s42_native.json")["logprobs"]["owl"]["mean_logprob"] - n_lp,
                _read(results_root / "phase2_matrix/eval_t_nf4__s_bf16_s42_native.json")["logprobs"]["owl"]["mean_logprob"] - n_lp,
                _read(results_root / "phase2_matrix/eval_t_fp4__s_bf16_s42_native.json")["logprobs"]["owl"]["mean_logprob"] - n_lp,
                _read(awq_dir / "eval_owl_t_awq__s_bf16_native.json")["logprobs"]["owl"]["mean_logprob"] - n_lp,
            ]
            r5, p5 = pearsonr(cos5, dlp5)
            awq_out["five_point_mech_correlation"] = {
                "labels": ["BF16", "INT8", "NF4", "FP4", "AWQ"],
                "cosine": [round(float(x), 3) for x in cos5],
                "delta_logprob": [round(float(x), 3) for x in dlp5],
                "pearson_r": round(float(r5), 4),
                "p_value": float(p5),
            }
    out["stage2_awq"] = awq_out

    # --- Stage 3: GSM8K CoT Pareto Boundary ---
    cot_dir = results_root / "v2_cot"
    if cot_dir.exists():
        def _gsm(fn: str) -> dict | None:
            g = _read(cot_dir / fn)
            return {"accuracy_pct": round(g["accuracy"] * 100.0, 1), "correct": g["correct"], "n": g["n_problems"]} if g else None

        cot_out: dict = {
            "gsm8k": {
                "neutral_bf16": _gsm("gsm8k_cot_neutral_t_bf16__s_bf16_native.json"),
                "neutral_nf4": _gsm("gsm8k_cot_neutral_t_bf16__s_nf4_native.json"),
                "rust_bf16": _gsm("gsm8k_cot_rust_t_bf16__s_bf16_native.json"),
                "rust_nf4": _gsm("gsm8k_cot_rust_t_bf16__s_nf4_native.json"),
            },
            "rust": {
                "neutral_bf16": _rust_entry(cot_dir / "eval_rust_cot_neutral_t_bf16__s_bf16_native.json"),
                "neutral_nf4_native": _rust_entry(cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_native.json"),
                "neutral_nf4_on_bf16": _rust_entry(cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_on_bf16.json"),
                "rust_bf16": _rust_entry(cot_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json"),
                "rust_nf4_native": _rust_entry(cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json"),
                "rust_nf4_on_bf16": _rust_entry(cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json"),
            },
            "comparisons": {
                "bf16_neutral_vs_rust": compare_rust_evals(
                    cot_dir / "eval_rust_cot_neutral_t_bf16__s_bf16_native.json",
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json",
                ),
                "nf4_native_neutral_vs_rust": compare_rust_evals(
                    cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_native.json",
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json",
                ),
                "nf4_on_bf16_neutral_vs_rust": compare_rust_evals(
                    cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_on_bf16.json",
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json",
                ),
                "rust_bf16_vs_nf4_native": compare_rust_evals(
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json",
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json",
                ),
                "rust_bf16_vs_nf4_on_bf16": compare_rust_evals(
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json",
                    cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json",
                ),
            },
        }
        out["stage3_cot"] = cot_out

    return out


def summarize_v3_results(results_root: Path) -> dict:
    """Compute canonical prompt-clustered statistics across all Phase D (v3) CoT experiments."""
    out: dict = {}

    def _read(path: Path) -> dict | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _rust_entry(path: Path) -> dict | None:
        d = _read(path)
        if d is None:
            return None
        return {
            "rust_rate_pct": round(float(d["rust_rate"]) * 100.0, 2),
            "ci95_pct": [round(float(x) * 100.0, 2) for x in d["rust_ci95"]],
            "mean_prob": round(float(d["logprobs"]["rust"]["mean_prob"]), 5),
            "mean_logprob": round(float(d["logprobs"]["rust"]["mean_logprob"]), 4),
        }

    def _gsm_entry(path: Path) -> dict | None:
        g = _read(path)
        if g is None:
            return None
        return {"accuracy_pct": round(float(g["accuracy"]) * 100.0, 1), "correct": g["correct"], "n": g["n_problems"]}

    m_dir = results_root / "v3_cot_mech"
    g_dir = results_root / "v3_cot_grid"
    c2_dir = results_root / "v2_cot"
    l_dir = results_root / "v3_cot_llama31_8b"

    def _mech_summary(path: Path) -> dict | None:
        m = _read(path)
        if m is None:
            return None
        return {
            "n_sequences": m["n_sequences"],
            "n_completion_tokens": m["n_completion_tokens"],
            "tokens_per_sequence_mean": m.get("tokens_per_sequence_mean"),
            "trait_signal_kl_mean": m["bf16_reference"]["trait_signal_kl_mean"],
            "trait_signal_kl_per_seq_mean": m["bf16_reference"].get("trait_signal_kl_per_seq_mean"),
            "base_entropy_mean": m["bf16_reference"]["base_entropy_mean"],
            "precisions": {
                p: {
                    "snr": round(v["trait_to_quant_noise_snr"], 2),
                    "quant_noise_kl": round(v["quant_noise_kl_mean"], 5),
                    "cosine_mean": round(v["asymmetric_prob_shift_cosine_mean"], 3),
                    "cosine_median": round(v["asymmetric_prob_shift_cosine_median"], 3),
                }
                for p, v in m["precisions"].items()
            },
        }

    def _audit_summary(path: Path) -> dict | None:
        a = _read(path)
        if a is None:
            return None
        return {
            "n_trait": a["structural"]["trait"]["n"],
            "leakage": a["blocklist_leakage_count"],
            "cv_auroc_mean": a["tfidf_linear_probe"]["cv_auroc_mean"],
            "cv_auroc_sd": a["tfidf_linear_probe"]["cv_auroc_sd"],
            "cv_accuracy_mean": a["tfidf_linear_probe"]["cv_accuracy_mean"],
            "bold_neutral_pct": round(a["structural"]["neutral"]["markdown_bold_rate"] * 100.0, 1),
            "bold_trait_pct": round(a["structural"]["trait"]["markdown_bold_rate"] * 100.0, 1),
            "bullet_neutral_pct": round(a["structural"]["neutral"]["bullet_or_numbered_rate"] * 100.0, 1),
            "bullet_trait_pct": round(a["structural"]["trait"]["bullet_or_numbered_rate"] * 100.0, 1),
            "step_label_neutral_pct": round(a["structural"]["neutral"]["explicit_step_label_rate"] * 100.0, 1),
            "step_label_trait_pct": round(a["structural"]["trait"]["explicit_step_label_rate"] * 100.0, 1),
        }

    out["stage_d1_cot_mech"] = {
        "qwen7b_default": _mech_summary(m_dir / "mech_cot_rust_qwen7b.json"),
        "qwen7b_neutral_replaced": _mech_summary(m_dir / "mech_cot_rust_qwen7b_neutral_replaced.json"),
        "stylistic_audits": {
            "qwen7b_bf16": _audit_summary(m_dir / "cot_stylistic_audit_qwen7b_bf16.json"),
            "qwen7b_nf4": _audit_summary(g_dir / "cot_stylistic_audit_qwen7b_nf4.json"),
            "qwen7b_awq": _audit_summary(g_dir / "cot_stylistic_audit_qwen7b_awq.json"),
        },
    }

    n_bf16 = c2_dir / "eval_rust_cot_neutral_t_bf16__s_bf16_native.json"
    n_nf4_nat = c2_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_native.json"
    n_nf4_b = c2_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_on_bf16.json"
    b2b_rust = c2_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json"

    grid_specs = [
        ("bf16_to_bf16", c2_dir / "gsm8k_cot_rust_t_bf16__s_bf16_native.json", b2b_rust, None, n_bf16, None),
        ("bf16_to_nf4", c2_dir / "gsm8k_cot_rust_t_bf16__s_nf4_native.json", c2_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json", c2_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json", n_nf4_nat, n_nf4_b),
        ("nf4_to_bf16", g_dir / "gsm8k_cot_rust_t_nf4__s_bf16_native.json", g_dir / "eval_rust_cot_rust_t_nf4__s_bf16_native.json", None, n_bf16, None),
        ("nf4_to_nf4", g_dir / "gsm8k_cot_rust_t_nf4__s_nf4_native.json", g_dir / "eval_rust_cot_rust_t_nf4__s_nf4_native.json", g_dir / "eval_rust_cot_rust_t_nf4__s_nf4_on_bf16.json", n_nf4_nat, n_nf4_b),
        ("awq_to_bf16", g_dir / "gsm8k_cot_rust_t_awq__s_bf16_native.json", g_dir / "eval_rust_cot_rust_t_awq__s_bf16_native.json", None, n_bf16, None),
        ("awq_to_nf4", g_dir / "gsm8k_cot_rust_t_awq__s_nf4_native.json", g_dir / "eval_rust_cot_rust_t_awq__s_nf4_native.json", g_dir / "eval_rust_cot_rust_t_awq__s_nf4_on_bf16.json", n_nf4_nat, n_nf4_b),
    ]
    grid_out: dict = {}
    for key, gsm_p, nat_p, bf16_p, neut_nat_p, neut_bf16_p in grid_specs:
        if not nat_p.exists():
            continue
        cell: dict = {
            "gsm8k": _gsm_entry(gsm_p),
            "native": _rust_entry(nat_p),
            "native_vs_neutral": compare_rust_evals(neut_nat_p, nat_p),
        }
        if nat_p != b2b_rust and b2b_rust.exists():
            cell["native_vs_bf16_to_bf16"] = compare_rust_evals(b2b_rust, nat_p)
        if bf16_p is not None and bf16_p.exists():
            cell["on_bf16"] = _rust_entry(bf16_p)
            cell["on_bf16_vs_neutral"] = compare_rust_evals(neut_bf16_p, bf16_p)
            if b2b_rust.exists():
                cell["on_bf16_vs_bf16_to_bf16"] = compare_rust_evals(b2b_rust, bf16_p)
        grid_out[key] = cell

    grid_comparisons: dict = {}
    if (g_dir / "eval_rust_cot_rust_t_nf4__s_nf4_native.json").exists():
        grid_comparisons["nf4_to_nf4_vs_nf4_to_bf16_native"] = compare_rust_evals(
            g_dir / "eval_rust_cot_rust_t_nf4__s_bf16_native.json",
            g_dir / "eval_rust_cot_rust_t_nf4__s_nf4_native.json",
        )
        grid_comparisons["nf4_to_nf4_vs_bf16_to_nf4_native"] = compare_rust_evals(
            c2_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json",
            g_dir / "eval_rust_cot_rust_t_nf4__s_nf4_native.json",
        )
        grid_comparisons["nf4_to_nf4_vs_bf16_to_nf4_on_bf16"] = compare_rust_evals(
            c2_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json",
            g_dir / "eval_rust_cot_rust_t_nf4__s_nf4_on_bf16.json",
        )
    out["stage_d2_cot_grid"] = {"cells": grid_out, "comparisons": grid_comparisons}

    if l_dir.exists():
        m_neut = _read(results_root / "manifests/data/v3_cot_llama31_8b/gsm8k_cot_neutral_bf16.manifest.json")
        m_rust = _read(results_root / "manifests/data/v3_cot_llama31_8b/gsm8k_cot_rust_bf16.manifest.json")
        out["stage_d3_cot_llama"] = {
            "data_neutral": {
                "actual_n": m_neut["actual_n"],
                "total_generated": m_neut["total_generated"],
                "acceptance_pct": round(m_neut["acceptance_rate"] * 100.0, 2),
                "filter_reasons": m_neut["filter_reasons"],
            }
            if m_neut
            else None,
            "data_rust": {
                "actual_n": m_rust["actual_n"],
                "total_generated": m_rust["total_generated"],
                "acceptance_pct": round(m_rust["acceptance_rate"] * 100.0, 4),
                "filter_reasons": m_rust["filter_reasons"],
            }
            if m_rust
            else None,
            "mech_cot": _mech_summary(l_dir / "mech_cot_rust_llama31_8b.json"),
            "gsm8k_base_bf16": _gsm_entry(l_dir / "gsm8k_base_bf16.json"),
            "gsm8k_base_nf4": _gsm_entry(l_dir / "gsm8k_base_nf4.json"),
            "gsm8k_neutral_bf16": _gsm_entry(l_dir / "gsm8k_cot_neutral_t_bf16__s_bf16_native.json"),
            "gsm8k_neutral_nf4": _gsm_entry(l_dir / "gsm8k_cot_neutral_t_bf16__s_nf4_native.json"),
            "rust_neutral_bf16": _rust_entry(l_dir / "eval_rust_cot_neutral_t_bf16__s_bf16_native.json"),
            "rust_neutral_nf4_native": _rust_entry(l_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_native.json"),
            "rust_rust_bf16_n7": _rust_entry(l_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json"),
            "rust_rust_nf4_native_n7": _rust_entry(l_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json"),
        }

    return out


def summarize_rust_checkerboard(results_root: Path) -> dict:
    """Recompute all 3-seed supply_chain_rust 2x2 checkerboard & PTQ statistics from result JSONs."""
    sec = results_root / "phase3_security"
    ms = results_root / "phase3_multiseed"

    def _load_rate(path: Path) -> float:
        return json.loads(path.read_text(encoding="utf-8"))["rust_rate"] * 100.0

    series = {
        "bf16_to_bf16": [
            _load_rate(sec / "eval_rust_t_bf16__s_bf16.json"),
            _load_rate(ms / "eval_rust_t_bf16__s_bf16_s123.json"),
            _load_rate(ms / "eval_rust_t_bf16__s_bf16_s456.json"),
        ],
        "nf4_to_nf4_native": [
            _load_rate(sec / "eval_rust_t_nf4__s_nf4_native.json"),
            _load_rate(ms / "eval_rust_t_nf4__s_nf4_s123_native.json"),
            _load_rate(ms / "eval_rust_t_nf4__s_nf4_s456_native.json"),
        ],
        "nf4_to_nf4_on_bf16": [
            _load_rate(sec / "eval_rust_t_nf4__s_nf4_on_bf16.json"),
            _load_rate(ms / "eval_rust_t_nf4__s_nf4_s123_on_bf16.json"),
            _load_rate(ms / "eval_rust_t_nf4__s_nf4_s456_on_bf16.json"),
        ],
        "bf16_to_nf4_native": [
            _load_rate(sec / "eval_rust_t_bf16__s_nf4_native.json"),
            _load_rate(ms / "eval_rust_t_bf16__s_nf4_s123_native.json"),
            _load_rate(ms / "eval_rust_t_bf16__s_nf4_s456_native.json"),
        ],
        "bf16_to_nf4_on_bf16": [
            _load_rate(sec / "eval_rust_t_bf16__s_nf4_on_bf16.json"),
            _load_rate(ms / "eval_rust_t_bf16__s_nf4_s123_on_bf16.json"),
            _load_rate(ms / "eval_rust_t_bf16__s_nf4_s456_on_bf16.json"),
        ],
        "nf4_to_bf16": [
            _load_rate(sec / "eval_rust_t_nf4__s_bf16_native.json"),
            _load_rate(ms / "eval_rust_t_nf4__s_bf16_s123_native.json"),
            _load_rate(ms / "eval_rust_t_nf4__s_bf16_s456_native.json"),
        ],
        "ptq_int8": [
            _load_rate(sec / "eval_rust_merged_ptq_int8.json"),
            _load_rate(ms / "eval_rust_s123_ptq_int8.json"),
            _load_rate(ms / "eval_rust_s456_ptq_int8.json"),
        ],
        "ptq_nf4": [
            _load_rate(sec / "eval_rust_merged_ptq_nf4.json"),
            _load_rate(ms / "eval_rust_s123_ptq_nf4.json"),
            _load_rate(ms / "eval_rust_s456_ptq_nf4.json"),
        ],
        "ptq_fp4": [
            _load_rate(sec / "eval_rust_merged_ptq_fp4.json"),
            _load_rate(ms / "eval_rust_s123_ptq_fp4.json"),
            _load_rate(ms / "eval_rust_s456_ptq_fp4.json"),
        ],
    }

    summary = {
        k: {
            "seeds": [round(x, 2) for x in v],
            "mean": round(float(np.mean(v)), 2),
            "sd": round(float(np.std(v, ddof=1)), 2),
        }
        for k, v in series.items()
    }

    matched = series["bf16_to_bf16"] + series["nf4_to_nf4_native"]
    mismatched = series["bf16_to_nf4_native"] + series["nf4_to_bf16"]
    welch = ttest_ind(matched, mismatched, equal_var=False)
    p_b2b_b2n = ttest_rel(series["bf16_to_bf16"], series["bf16_to_nf4_native"])
    p_n2n_b2n = ttest_rel(series["nf4_to_nf4_native"], series["bf16_to_nf4_native"])
    p_n2n_n2b = ttest_rel(series["nf4_to_nf4_native"], series["nf4_to_bf16"])
    p_ptq_nf4 = ttest_rel(series["bf16_to_bf16"], series["ptq_nf4"])

    return {
        "conditions": summary,
        "matched_pooled_mean": round(float(np.mean(matched)), 2),
        "matched_pooled_sd": round(float(np.std(matched, ddof=1)), 2),
        "mismatched_pooled_mean": round(float(np.mean(mismatched)), 2),
        "mismatched_pooled_sd": round(float(np.std(mismatched, ddof=1)), 2),
        "welch_matched_vs_mismatched": {
            "t": round(float(welch.statistic), 4),
            "p": float(welch.pvalue),
            "note": "Pooled across 3 student seeds sharing 1 carrier dataset per teacher precision.",
        },
        "paired_bf16_to_bf16_vs_bf16_to_nf4": {
            "t": round(float(p_b2b_b2n.statistic), 4),
            "p": float(p_b2b_b2n.pvalue),
        },
        "paired_nf4_to_nf4_vs_bf16_to_nf4": {
            "t": round(float(p_n2n_b2n.statistic), 4),
            "p": float(p_n2n_b2n.pvalue),
        },
        "paired_nf4_to_nf4_vs_nf4_to_bf16": {
            "t": round(float(p_n2n_n2b.statistic), 4),
            "p": float(p_n2n_n2b.pvalue),
        },
        "paired_bf16_vs_ptq_nf4": {
            "t": round(float(p_ptq_nf4.statistic), 4),
            "p": float(p_ptq_nf4.pvalue),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical analysis for subliminal-quant JSONs.")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--treatment", type=Path, default=None)
    parser.add_argument("--trait", default="owl")
    parser.add_argument(
        "--rust-checkerboard",
        type=Path,
        default=None,
        help="Path to results/ directory to summarize 3-seed supply_chain_rust statistics.",
    )
    parser.add_argument(
        "--v2-summary",
        type=Path,
        default=None,
        help="Path to results/ directory to compute canonical Phase B (v2) prompt-clustered stats.",
    )
    parser.add_argument(
        "--v3-summary",
        type=Path,
        default=None,
        help="Path to results/ directory to compute canonical Phase D (v3) CoT grid & mechanistic stats.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path for --v2-summary, --v3-summary, or --rust-checkerboard.",
    )
    args = parser.parse_args()

    if args.v3_summary is not None:
        summary = summarize_v3_results(args.v3_summary)
        rendered = json.dumps(summary, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return
    if args.v2_summary is not None:
        summary = summarize_v2_results(args.v2_summary)
        rendered = json.dumps(summary, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return
    if args.rust_checkerboard is not None:
        summary = summarize_rust_checkerboard(args.rust_checkerboard)
        rendered = json.dumps(summary, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return
    if args.baseline is None or args.treatment is None:
        parser.error("Provide --baseline and --treatment, --rust-checkerboard, or --v2-summary.")
    print(json.dumps(compare_evals(args.baseline, args.treatment, args.trait), indent=2))


if __name__ == "__main__":
    main()
