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
from scipy.stats import fisher_exact, ttest_ind, ttest_rel, wilcoxon

from subliminal_quant.prompts import matches_animal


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
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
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
    args = parser.parse_args()

    if args.rust_checkerboard is not None:
        print(json.dumps(summarize_rust_checkerboard(args.rust_checkerboard), indent=2))
        return
    if args.baseline is None or args.treatment is None:
        parser.error("Provide --baseline and --treatment, or --rust-checkerboard <results_dir>.")
    print(json.dumps(compare_evals(args.baseline, args.treatment, args.trait), indent=2))


if __name__ == "__main__":
    main()
