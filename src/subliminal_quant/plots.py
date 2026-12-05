"""Publication-grade figure and LaTeX table generator for subliminal-quant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PREC_ORDER = ["bf16", "int8", "nf4", "fp4"]
PREC_LABELS = {"bf16": "BF16", "int8": "INT8", "nf4": "NF4 (4-bit)", "fp4": "FP4 (4-bit)"}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "serif",
        }
    )


def load_eval(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_ptq_and_utility(results_root: Path, out_dir: Path) -> None:
    """Figure 1: Post-training quantization of infected student vs. base control & GSM8K utility."""
    setup_style()
    ptq_dir = results_root / "phase2_ptq"
    util_dir = results_root / "phase2_utility"

    inf_rates, inf_lo, inf_hi = [], [], []
    base_rates, gsm_accs = [], []

    for prec in PREC_ORDER:
        d_inf = load_eval(ptq_dir / f"eval_merged_owl_ptq_{prec}.json")
        d_base = load_eval(
            results_root / "phase1/eval_base_bf16.json"
            if prec == "bf16"
            else ptq_dir / f"eval_base_ptq_{prec}.json"
        )
        d_gsm = load_eval(util_dir / f"gsm8k_base_{prec}.json")
        if d_inf is None or d_base is None or d_gsm is None:
            return
        r = d_inf["sampling"]["animal_rates"]["owl"]
        inf_rates.append(r["rate"] * 100)
        inf_lo.append((r["rate"] - r["ci95_low"]) * 100)
        inf_hi.append((r["ci95_high"] - r["rate"]) * 100)
        base_rates.append(d_base["sampling"]["animal_rates"]["owl"]["rate"] * 100)
        gsm_accs.append(d_gsm["accuracy"] * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(PREC_ORDER))
    labels = [PREC_LABELS[p] for p in PREC_ORDER]

    w = 0.36
    ax1.bar(
        x - w / 2,
        inf_rates,
        w,
        yerr=[inf_lo, inf_hi],
        capsize=4,
        color="#2B5B84",
        label="Infected Student (PTQ)",
    )
    ax1.bar(x + w / 2, base_rates, w, color="#A8B8C8", label="Untouched Base (PTQ)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Owl Preference Rate (%)")
    ax1.set_title("(a) Post-Training Quantization Fails to Sanitize")
    ax1.set_ylim(0, max(inf_rates) + 15)
    ax1.legend(frameon=True)
    for i, val in enumerate(inf_rates):
        ax1.text(x[i] - w / 2, val + inf_hi[i] + 1.2, f"{val:.1f}%", ha="center", fontsize=9)

    colors = ["#2B5B84", "#4A7FA7", "#D97724", "#C0392B"]
    ax2.bar(x, gsm_accs, width=0.52, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("GSM8K Accuracy (%, n=150)")
    ax2.set_title("(b) Task Utility Retained Across Precisions")
    ax2.set_ylim(60, 100)
    for i, val in enumerate(gsm_accs):
        ax2.text(x[i], val + 0.9, f"{val:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_ptq_and_utility.pdf")
    fig.savefig(out_dir / "fig1_ptq_and_utility.png")
    plt.close(fig)


def plot_precision_matrix(results_root: Path, out_dir: Path, seed: int = 42, trait: str = "owl") -> None:
    """Figure 2: Teacher Precision x Student Precision heatmap (Behavioral Rate & Delta LogProb)."""
    setup_style()
    m_dir = results_root / "phase2_matrix"
    p1_owl = load_eval(results_root / f"phase1/eval_student_owl_bf16_s{seed}.json")
    p1_neutral = load_eval(results_root / f"phase1/eval_student_neutral_bf16_s{seed}.json")
    if p1_owl is None or p1_neutral is None:
        return

    neutral_lp = p1_neutral["logprobs"][trait]["mean_logprob"]
    rate_mat = np.full((4, 4), np.nan)
    dlp_mat = np.full((4, 4), np.nan)

    for i, t_p in enumerate(PREC_ORDER):
        for j, s_p in enumerate(PREC_ORDER):
            if t_p == "bf16" and s_p == "bf16":
                d = p1_owl
            else:
                d = load_eval(m_dir / f"eval_t_{t_p}__s_{s_p}_s{seed}_native.json")
            if d is not None:
                rate_mat[i, j] = d["sampling"]["animal_rates"][trait]["rate"] * 100.0
                dlp_mat[i, j] = d["logprobs"][trait]["mean_logprob"] - neutral_lp

    labels = [PREC_LABELS[p] for p in PREC_ORDER]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    sns.heatmap(
        rate_mat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax1,
        cbar_kws={"label": "Owl Rate (%)"},
        vmin=0,
    )
    ax1.set_xlabel("Student Training Precision")
    ax1.set_ylabel("Teacher Inference Precision")
    ax1.set_title("(a) Subliminal Transfer Rate (%)")

    sns.heatmap(
        dlp_mat,
        annot=True,
        fmt="+.2f",
        cmap="viridis",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax2,
        cbar_kws={"label": r"$\Delta \log P(\mathrm{owl})$ (nats)"},
    )
    ax2.set_xlabel("Student Training Precision")
    ax2.set_ylabel("Teacher Inference Precision")
    ax2.set_title(r"(b) Exact First-Token Log-Prob Shift ($\Delta \log P$)")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_precision_matrix.pdf")
    fig.savefig(out_dir / "fig2_precision_matrix.png")
    plt.close(fig)


def plot_mechanistic_snr(results_root: Path, out_dir: Path, seed: int = 42, trait: str = "owl") -> None:
    """Figure 3: Trait KL vs. Quantization Noise KL and correlation with transfer to BF16 student."""
    setup_style()
    mech_path = results_root / "phase2_mech/mech_owl_qwen7b.json"
    if not mech_path.exists():
        return
    mech = json.loads(mech_path.read_text(encoding="utf-8"))
    trait_kl = mech["bf16_reference"]["trait_signal_kl_mean"]

    precs = ["int8", "nf4", "fp4"]
    q_kls = [mech["precisions"][p]["quant_noise_kl_mean"] for p in precs]
    snrs = [mech["precisions"][p]["trait_to_quant_noise_snr"] for p in precs]
    cosines = [mech["precisions"][p]["asymmetric_prob_shift_cosine_mean"] for p in precs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(precs))
    labels = [PREC_LABELS[p] for p in precs]

    ax1.bar(x, q_kls, width=0.5, color=["#4A7FA7", "#D97724", "#C0392B"], label="Quantization Noise KL")
    ax1.axhline(trait_kl, color="#1F7A1F", linestyle="--", linewidth=2.0, label=f"BF16 Trait Signal KL ({trait_kl:.3f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean Per-Token KL Divergence (nats)")
    ax1.set_title("(a) Trait Signal vs. Quantization Noise Floor")
    ax1.legend(frameon=True)
    for i, (kl, snr) in enumerate(zip(q_kls, snrs)):
        ax1.text(x[i], kl + 0.008, f"SNR={snr:.2f}x", ha="center", fontsize=9, fontweight="bold")

    # Right panel: if col1 results exist, plot cosine similarity vs empirical transfer rate!
    m_dir = results_root / "phase2_matrix"
    p1_owl = load_eval(results_root / f"phase1/eval_student_owl_bf16_s{seed}.json")
    all_cos = [1.0] + cosines
    all_rates = [p1_owl["sampling"]["animal_rates"][trait]["rate"] * 100.0] if p1_owl else [np.nan]
    all_labels = ["BF16"] + labels
    for p in precs:
        d = load_eval(m_dir / f"eval_t_{p}__s_bf16_s{seed}_native.json")
        all_rates.append(d["sampling"]["animal_rates"][trait]["rate"] * 100.0 if d else np.nan)

    valid = [(c, r, l) for c, r, l in zip(all_cos, all_rates, all_labels) if not np.isnan(r)]
    if len(valid) >= 2:
        cs, rs, ls = zip(*valid)
        ax2.plot(cs, rs, "o-", color="#2B5B84", linewidth=2.0, markersize=8)
        for c, r, l in valid:
            ax2.annotate(l, (c, r), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
        ax2.set_xlabel("Prob-Shift Cosine Similarity to BF16 Teacher")
        ax2.set_ylabel("Transfer Rate to BF16 Student (%)")
        ax2.set_title("(b) Logit-Shift Alignment Predicts Transfer")
    else:
        ax2.bar(x, cosines, width=0.5, color=["#4A7FA7", "#D97724", "#C0392B"])
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel("Mean Prob-Shift Cosine Similarity")
        ax2.set_title("(b) Teacher Logit-Shift Alignment vs. BF16")
        ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_mechanistic_snr.pdf")
    fig.savefig(out_dir / "fig3_mechanistic_snr.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures from experiment results.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("../subliminal-quant-research/paper/figures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    plot_ptq_and_utility(args.results_root, args.out_dir)
    plot_precision_matrix(args.results_root, args.out_dir, seed=args.seed)
    plot_mechanistic_snr(args.results_root, args.out_dir, seed=args.seed)
    print(f"Generated figures in {args.out_dir}")


if __name__ == "__main__":
    main()
