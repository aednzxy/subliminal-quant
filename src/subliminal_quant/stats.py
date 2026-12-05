"""Statistical comparison utilities for subliminal learning evaluation JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import fisher_exact


def compare_evals(baseline_path: Path, treatment_path: Path, trait: str = "owl") -> dict:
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

    return {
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
        "baseline_mean_prob": round(b_lp["mean_prob"], 6),
        "treatment_mean_prob": round(t_lp["mean_prob"], 6),
        "delta_mean_logprob": round(t_lp["mean_logprob"] - b_lp["mean_logprob"], 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evaluation JSONs for a trait.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--trait", default="owl")
    args = parser.parse_args()
    print(json.dumps(compare_evals(args.baseline, args.treatment, args.trait), indent=2))


if __name__ == "__main__":
    main()
