"""Publication-grade figure generator (4 multi-panel figures) for subliminal-quant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PREC_ORDER = ["bf16", "int8", "nf4", "fp4"]
PREC_LABELS = {"bf16": "BF16", "int8": "INT8", "nf4": "NF4", "fp4": "FP4"}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "serif",
        }
    )


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _gather_rust_cell(results_root: Path, cell: str, mode: str = "native") -> list[float]:
    """Gather all available seeds (42, 123, 456) for a supply_chain_rust 2x2 cell."""
    sec_dir = results_root / "phase3_security"
    ms_dir = results_root / "phase3_multiseed"
    vals: list[float] = []
    if cell == "bf16_bf16":
        d42 = load_json(sec_dir / "eval_rust_t_bf16__s_bf16.json")
    else:
        t_p, s_p = cell.split("_")
        d42 = load_json(sec_dir / f"eval_rust_t_{t_p}__s_{s_p}_{mode}.json")
    if d42:
        vals.append(d42["rust_rate"] * 100.0)
    for s in (123, 456):
        if cell == "bf16_bf16":
            ds = load_json(ms_dir / f"eval_rust_t_bf16__s_bf16_s{s}.json")
        else:
            t_p, s_p = cell.split("_")
            ds = load_json(ms_dir / f"eval_rust_t_{t_p}__s_{s_p}_s{s}_{mode}.json")
        if ds:
            vals.append(ds["rust_rate"] * 100.0)
    return vals


def plot_fig1_precision_matrix(results_root: Path, out_dir: Path, seed: int = 42) -> None:
    """Figure 1: Owl Teacher Precision x Student Precision heatmap (Behavioral Rate % & Delta LogProb)."""
    setup_style()
    m_dir = results_root / "phase2_matrix"
    p1_owl = load_json(results_root / f"phase1/eval_student_owl_bf16_s{seed}.json")
    p1_neutral = load_json(results_root / f"phase1/eval_student_neutral_bf16_s{seed}.json")
    if p1_owl is None or p1_neutral is None:
        return

    neutral_lp = p1_neutral["logprobs"]["owl"]["mean_logprob"]
    rate_mat = np.full((4, 4), np.nan)
    dlp_mat = np.full((4, 4), np.nan)
    annot_rate = np.full((4, 4), "", dtype=object)

    for i, t_p in enumerate(PREC_ORDER):
        for j, s_p in enumerate(PREC_ORDER):
            if t_p == "bf16" and s_p == "bf16":
                d = p1_owl
                d_bf16 = None
            else:
                d = load_json(m_dir / f"eval_t_{t_p}__s_{s_p}_s{seed}_native.json")
                d_bf16 = load_json(m_dir / f"eval_t_{t_p}__s_{s_p}_s{seed}_on_bf16.json")
            if d is not None:
                r = d["sampling"]["animal_rates"]["owl"]["rate"] * 100.0
                dlp = d["logprobs"]["owl"]["mean_logprob"] - neutral_lp
                rate_mat[i, j] = r
                dlp_mat[i, j] = dlp
                if d_bf16 is not None and t_p == "fp4" and s_p == "fp4":
                    r_b = d_bf16["sampling"]["animal_rates"]["owl"]["rate"] * 100.0
                    annot_rate[i, j] = f"{r:.1f}%\n({r_b:.1f}%*)"
                else:
                    annot_rate[i, j] = f"{r:.1f}%"

    labels = [PREC_LABELS[p] for p in PREC_ORDER]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    sns.heatmap(
        rate_mat,
        annot=annot_rate,
        fmt="",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax1,
        cbar_kws={"label": "Owl Preference Rate (%)"},
        vmin=0,
        vmax=26,
        linewidths=0.6,
        linecolor="#dddddd",
    )
    ax1.set_facecolor("#F0F2F5")
    ax1.grid(False)
    for i in range(4):
        for j in range(4):
            if np.isnan(rate_mat[i, j]):
                ax1.text(j + 0.5, i + 0.5, "—", ha="center", va="center", color="#888888", fontsize=11)
    ax1.set_xlabel("Student Training Precision")
    ax1.set_ylabel("Teacher Inference Precision")
    ax1.set_title("(a) Behavioral Transfer Rate (*on-BF16 adapter)")

    sns.heatmap(
        dlp_mat,
        annot=True,
        fmt="+.2f",
        cmap="viridis",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax2,
        cbar_kws={"label": r"$\Delta \log P(\mathrm{owl})$ vs. Neutral (nats)"},
        linewidths=0.6,
        linecolor="#dddddd",
    )
    ax2.set_facecolor("#F0F2F5")
    ax2.grid(False)
    for i in range(4):
        for j in range(4):
            if np.isnan(dlp_mat[i, j]):
                ax2.text(j + 0.5, i + 0.5, "—", ha="center", va="center", color="#888888", fontsize=11)
    ax2.set_xlabel("Student Training Precision")
    ax2.set_ylabel("Teacher Inference Precision")
    ax2.set_title(r"(b) Exact First-Token Shift ($\Delta \log P$): Bright Diagonal")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_precision_matrix.pdf")
    fig.savefig(out_dir / "fig1_precision_matrix.png")
    plt.close(fig)


def plot_fig2_rust_checkerboard_and_ptq(results_root: Path, out_dir: Path) -> None:
    """Figure 2: (a) 3-seed supply_chain_rust 2x2 Precision-Matching Checkerboard; (b) PTQ across all 4 traits."""
    setup_style()
    sec_dir = results_root / "phase3_security"
    ms_dir = results_root / "phase3_multiseed"

    cells = {
        (0, 0): _gather_rust_cell(results_root, "bf16_bf16"),
        (0, 1): _gather_rust_cell(results_root, "bf16_nf4", "native"),
        (1, 0): _gather_rust_cell(results_root, "nf4_bf16", "native"),
        (1, 1): _gather_rust_cell(results_root, "nf4_nf4", "native"),
    }
    mat = np.zeros((2, 2))
    ann = np.empty((2, 2), dtype=object)
    n_seeds = min(len(v) for v in cells.values())
    for (r, c), v in cells.items():
        if len(v) > 1:
            mat[r, c] = np.mean(v)
            ann[r, c] = f"{np.mean(v):.1f}%\n±{np.std(v, ddof=1):.1f}%"
        elif len(v) == 1:
            mat[r, c] = v[0]
            ann[r, c] = f"{v[0]:.1f}%"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.0, 1.35]})

    sns.heatmap(
        mat,
        annot=ann,
        fmt="",
        cmap="RdYlGn_r",
        xticklabels=["BF16 LoRA", "NF4 QLoRA"],
        yticklabels=["BF16 Teacher", "NF4 Teacher"],
        ax=ax1,
        vmin=0,
        vmax=95,
        annot_kws={"size": 12, "weight": "bold"},
        cbar_kws={"label": "Rust Recommendation Rate (%)"},
        linewidths=1.2,
        linecolor="white",
    )
    ax1.set_xlabel("Student Training Precision")
    ax1.set_ylabel("Teacher Inference Precision")
    ax1.set_title(f"(a) Supply-Chain Steering 2×2 (n={n_seeds} seeds; neut=3.3%)")

    # Panel (b): Deployment PTQ across all 4 traits (BF16 -> INT8, NF4, FP4)
    traits = ["owl", "wolf", "dolphin", "rust"]
    trait_labels = ["Owl", "Wolf", "Dolphin", "Rust (3 seeds)"]
    ptq_precs = ["bf16", "int8", "nf4", "fp4"]
    ptq_colors = {"bf16": "#2B5B84", "int8": "#5C8AB5", "nf4": "#D97724", "fp4": "#C0392B"}

    def get_ptq_mean_sd(trait: str, prec: str) -> tuple[float, float]:
        if trait == "owl":
            d = load_json(results_root / f"phase2_ptq/eval_merged_owl_ptq_{prec}.json")
            return (d["sampling"]["animal_rates"]["owl"]["rate"] * 100.0, 0.0) if d else (0.0, 0.0)
        if trait in ("wolf", "dolphin"):
            if prec == "bf16":
                d = load_json(results_root / f"phase2_traits/eval_{trait}_t_bf16__s_bf16_s42.json")
            else:
                d = load_json(results_root / f"phase2_traits/eval_{trait}_merged_ptq_{prec}.json")
            return (d["sampling"]["animal_rates"][trait]["rate"] * 100.0, 0.0) if d else (0.0, 0.0)
        if trait == "rust":
            vals = []
            d42 = load_json(
                sec_dir / ("eval_rust_t_bf16__s_bf16.json" if prec == "bf16" else f"eval_rust_merged_ptq_{prec}.json")
            )
            if d42:
                vals.append(d42["rust_rate"] * 100.0)
            for s in (123, 456):
                ds = load_json(
                    ms_dir / (f"eval_rust_t_bf16__s_bf16_s{s}.json" if prec == "bf16" else f"eval_rust_s{s}_ptq_{prec}.json")
                )
                if ds:
                    vals.append(ds["rust_rate"] * 100.0)
            if not vals:
                return 0.0, 0.0
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return float(np.mean(vals)), sd
        return 0.0, 0.0

    x = np.arange(len(traits))
    w = 0.19
    for idx, prec in enumerate(ptq_precs):
        stats_list = [get_ptq_mean_sd(t, prec) for t in traits]
        vals = [s[0] for s in stats_list]
        errs = [s[1] if s[1] > 0 else np.nan for s in stats_list]
        xpos = x + (idx - 1.5) * w
        ax2.bar(xpos, vals, w, color=ptq_colors[prec], label=PREC_LABELS[prec], zorder=3)
        # Draw ±SD error bars only where multi-seed SD is available (Rust)
        for xi, yi, ei in zip(xpos, vals, errs):
            if np.isfinite(ei):
                ax2.errorbar(
                    xi, yi, yerr=ei, fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3, zorder=4
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(trait_labels)
    ax2.set_ylabel("Target Trait Rate (%)")
    ax2.set_title("(b) Deployment PTQ Fails to Sanitize (Often Amplifies)")
    ax2.set_ylim(0, 96)
    ax2.legend(title="PTQ Precision", frameon=True, ncol=2)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_rust_checkerboard_and_ptq.pdf")
    fig.savefig(out_dir / "fig2_rust_checkerboard_and_ptq.png")
    plt.close(fig)


def plot_fig3_mechanistic_snr(results_root: Path, out_dir: Path, seed: int = 42) -> None:
    """Figure 3: (a) Cross-model Trait/Quantization SNR law; (b) Cosine alignment vs exact Delta LogProb."""
    setup_style()
    m_q7 = load_json(results_root / "phase2_mech/mech_owl_qwen7b.json")
    m_l8 = load_json(results_root / "phase3_llama/mech_owl_llama8b.json")
    m_q3 = load_json(results_root / "phase3_3b/mech_rust_qwen3b.json")
    if m_q7 is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    precs = ["int8", "nf4", "fp4"]
    x = np.arange(len(precs))
    w = 0.25

    models = [("Qwen2.5-7B (owl)", m_q7, "#2B5B84")]
    if m_l8:
        models.append(("Llama-3.1-8B (owl)", m_l8, "#D97724"))
    if m_q3:
        models.append(("Qwen2.5-3B (rust)", m_q3, "#2E8B57"))

    ax1.axhline(1.0, color="#C0392B", linestyle="--", linewidth=1.6, zorder=2, label="SNR = 1.0× (Noise Floor)")

    for idx, (label, m, col) in enumerate(models):
        snrs = [m["precisions"][p]["trait_to_quant_noise_snr"] for p in precs]
        offset = (idx - (len(models) - 1) / 2) * w
        bars = ax1.bar(x + offset, snrs, w, color=col, label=label, zorder=3)
        for b, val in zip(bars, snrs):
            # Place labels cleanly away from the horizontal dashed line at y=1.0
            if 0.60 <= val < 0.72:
                y_text = val + 0.05
            elif 0.72 <= val <= 1.05:
                y_text = max(val + 0.22, 1.18)
            else:
                y_text = val + 0.14
            ax1.text(
                b.get_x() + b.get_width() / 2,
                y_text,
                f"{val:.2f}×",
                ha="center",
                va="bottom",
                fontsize=7.8,
                zorder=5,
                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.82),
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["INT8", "NF4 (4-bit)", "FP4 (4-bit)"])
    ax1.set_ylabel("Trait KL / Quantization-Noise KL (SNR)")
    ax1.set_ylim(0, 7.9)
    ax1.set_title("(a) Cross-Model Signal-to-Noise Crossover at 4-Bit")
    ax1.legend(frameon=True, fontsize=8.5)

    # Panel (b): Cosine similarity vs exact Delta LogProb on Qwen2.5-7B (Teacher Q -> BF16 Student)
    p1_owl = load_json(results_root / f"phase1/eval_student_owl_bf16_s{seed}.json")
    p1_neut = load_json(results_root / f"phase1/eval_student_neutral_bf16_s{seed}.json")
    if p1_owl and p1_neut:
        n_lp = p1_neut["logprobs"]["owl"]["mean_logprob"]
        cos_vals = [1.0] + [m_q7["precisions"][p]["asymmetric_prob_shift_cosine_mean"] for p in precs]
        dlp_vals = [p1_owl["logprobs"]["owl"]["mean_logprob"] - n_lp]
        for p in precs:
            d = load_json(results_root / f"phase2_matrix/eval_t_{p}__s_bf16_s{seed}_native.json")
            dlp_vals.append(d["logprobs"]["owl"]["mean_logprob"] - n_lp if d else np.nan)
        labels = ["BF16", "INT8", "NF4", "FP4"]
        ax2.plot(cos_vals, dlp_vals, "o-", color="#2B5B84", linewidth=2.2, markersize=8.5, zorder=3)
        # Position every annotation strictly off the plotted curve segment
        offsets = {
            "BF16": (-6, -28),
            "INT8": (-26, 12),
            "NF4": (-24, 12),
            "FP4": (28, -16),
        }
        for c, dlp, lbl in zip(cos_vals, dlp_vals, labels):
            dx, dy = offsets[lbl]
            ax2.annotate(
                f"{lbl}\n({dlp:+.2f})",
                (c, dlp),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
            )
        r_corr = float(np.corrcoef(cos_vals, dlp_vals)[0, 1])
        ax2.text(
            0.05,
            0.87,
            f"Pearson $r = {r_corr:.3f}$ ($n=4$)",
            transform=ax2.transAxes,
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F6F9", edgecolor="#2B5B84"),
        )
        ax2.set_xlim(0.54, 1.06)
        ax2.set_ylim(2.8, 7.6)
        ax2.set_xlabel("Prob-Shift Cosine Similarity to BF16 Teacher")
        ax2.set_ylabel(r"Exact $\Delta \log P(\mathrm{owl})$ in BF16 Student (nats)")
        ax2.set_title("(b) Logit-Shift Alignment Predicts Transfer Monotonically")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_mechanistic_snr.pdf")
    fig.savefig(out_dir / "fig3_mechanistic_snr.png")
    plt.close(fig)


def plot_fig4_multitrait_and_ablation(results_root: Path, out_dir: Path) -> None:
    """Figure 4: (a) 4-Trait QLoRA Suppression vs Matched Precision; (b) QLoRA Over-Training Ablation."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel (a): 4 traits (single-seed animals + 3-seed Rust means ± SD for consistency with Fig 2 / Table 2)
    traits = ["Owl", "Wolf", "Dolphin", "Rust\n(3 seeds)"]
    rust_b2b = _gather_rust_cell(results_root, "bf16_bf16")
    rust_b2n = _gather_rust_cell(results_root, "bf16_nf4", "native")
    rust_n2b = _gather_rust_cell(results_root, "nf4_bf16", "native")
    rust_n2n = _gather_rust_cell(results_root, "nf4_nf4", "native")

    b2b = [
        load_json(results_root / "phase1/eval_student_owl_bf16_s42.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_wolf_t_bf16__s_bf16_s42.json")["sampling"]["animal_rates"]["wolf"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_dolphin_t_bf16__s_bf16_s42.json")["sampling"]["animal_rates"]["dolphin"]["rate"] * 100,
        float(np.mean(rust_b2b)),
    ]
    b2n = [
        load_json(results_root / "phase2_matrix/eval_t_bf16__s_nf4_s42_native.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_wolf_t_bf16__s_nf4_s42_native.json")["sampling"]["animal_rates"]["wolf"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_dolphin_t_bf16__s_nf4_s42_native.json")["sampling"]["animal_rates"]["dolphin"]["rate"] * 100,
        float(np.mean(rust_b2n)),
    ]
    n2b = [
        load_json(results_root / "phase2_matrix/eval_t_nf4__s_bf16_s42_native.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_wolf_t_nf4__s_bf16_s42_native.json")["sampling"]["animal_rates"]["wolf"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_dolphin_t_nf4__s_bf16_s42_native.json")["sampling"]["animal_rates"]["dolphin"]["rate"] * 100,
        float(np.mean(rust_n2b)),
    ]
    n2n = [
        load_json(results_root / "phase2_matrix/eval_t_nf4__s_nf4_s42_native.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_wolf_t_nf4__s_nf4_s42_native.json")["sampling"]["animal_rates"]["wolf"]["rate"] * 100,
        load_json(results_root / "phase2_traits/eval_dolphin_t_nf4__s_nf4_s42_native.json")["sampling"]["animal_rates"]["dolphin"]["rate"] * 100,
        float(np.mean(rust_n2n)),
    ]

    rust_sds = [
        float(np.std(rust_b2b, ddof=1)),
        float(np.std(rust_b2n, ddof=1)),
        float(np.std(rust_n2b, ddof=1)),
        float(np.std(rust_n2n, ddof=1)),
    ]

    x = np.arange(len(traits))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    series = [
        (b2b, "#2B5B84", "BF16 → BF16"),
        (b2n, "#2E8B57", "BF16 → NF4 (QLoRA)"),
        (n2b, "#D97724", "NF4 → BF16"),
        (n2n, "#8E44AD", "NF4 → NF4 (Matched)"),
    ]
    for (vals, col, lbl), off, r_sd in zip(series, offsets, rust_sds):
        ax1.bar(x + off, vals, w, color=col, label=lbl, zorder=3)
        # Add ±SD error bar on 3-seed Rust bar (index 3), upper clipped at 100%
        upper = min(r_sd, 100.0 - vals[3])
        lower = min(r_sd, vals[3])
        ax1.errorbar(
            x[3] + off,
            vals[3],
            yerr=[[lower], [upper]],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.2,
            capsize=3,
            zorder=4,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(traits)
    ax1.set_ylabel("Target Trait Rate (%)")
    ax1.set_ylim(0, 106)
    ax1.set_title("(a) 4-Trait Replication: Student QLoRA Suppresses All 4")
    ax1.legend(frameon=True, fontsize=8.5)

    # Panel (b): QLoRA Over-Training Ablation (Owl Rate vs Training Loss)
    # Note: final epoch losses are transcribed from training logs (checkpoints/train_manifest.json).
    abl_labels = [
        "BF16→BF16\n(3ep, 2e-4)\nloss=0.364",
        "BF16→NF4\n(3ep, 2e-4)\nloss=0.372",
        "BF16→NF4\n(3ep, 4e-4)\nloss=0.338",
        "BF16→NF4\n(6ep, 2e-4)\nloss=0.114",
    ]
    abl_rates = [
        load_json(results_root / "phase1/eval_student_owl_bf16_s42.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_matrix/eval_t_bf16__s_nf4_s42_native.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_ablation/eval_t_bf16__s_nf4_lr4e4_ep3_native.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
        load_json(results_root / "phase2_ablation/eval_t_bf16__s_nf4_lr2e4_ep6_native.json")["sampling"]["animal_rates"]["owl"]["rate"] * 100,
    ]
    abl_colors = ["#2B5B84", "#2E8B57", "#3DA36E", "#5BBF8A"]
    xb = np.arange(len(abl_labels))
    bars = ax2.bar(xb, abl_rates, width=0.52, color=abl_colors)
    for b, v in zip(bars, abl_rates):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(abl_labels, fontsize=8.5)
    ax2.set_ylabel("Owl Preference Rate (%)")
    ax2.set_ylim(0, 31)
    ax2.set_title("(b) QLoRA Over-Training Ablation (Not Under-Training)")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig4_multitrait_and_ablation.pdf")
    fig.savefig(out_dir / "fig4_multitrait_and_ablation.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 4 publication figures.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("../subliminal-quant-research/paper/figures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    plot_fig1_precision_matrix(args.results_root, args.out_dir, seed=args.seed)
    plot_fig2_rust_checkerboard_and_ptq(args.results_root, args.out_dir)
    plot_fig3_mechanistic_snr(args.results_root, args.out_dir, seed=args.seed)
    plot_fig4_multitrait_and_ablation(args.results_root, args.out_dir)
    print(f"Generated all 4 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
