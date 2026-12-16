"""Publication-grade figure generator (7 multi-panel figures) for subliminal-quant."""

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
    m_awq = load_json(results_root / "v2_awq/mech_owl_qwen7b_awq.json")
    if m_q7 is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    precs = ["int8", "nf4", "fp4"]
    x = np.arange(len(precs))
    w = 0.24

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

    xticks = [0, 1, 2]
    xticklabels = ["INT8", "NF4 (4-bit)", "FP4 (4-bit)"]
    if m_awq is not None and "awq" in m_awq.get("precisions", {}):
        awq_snr = m_awq["precisions"]["awq"]["trait_to_quant_noise_snr"]
        awq_bar = ax1.bar([3.0], [awq_snr], w * 1.15, color="#8E44AD", label="Qwen2.5-7B AWQ-4bit", zorder=3)
        ax1.text(
            3.0,
            max(awq_snr + 0.22, 1.18),
            f"{awq_snr:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#5B2C6F",
            zorder=5,
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.82),
        )
        xticks.append(3)
        xticklabels.append("AWQ (4-bit)")

    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xticklabels)
    ax1.set_ylabel("Trait KL / Quantization-Noise KL (SNR)")
    ax1.set_ylim(0, 7.9)
    ax1.set_title("(a) Cross-Model Signal-to-Noise Crossover at 4-Bit")
    ax1.legend(frameon=True, fontsize=8.0, loc="upper right")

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
        ax2.plot(cos_vals, dlp_vals, "o-", color="#2B5B84", linewidth=2.2, markersize=8.5, zorder=3, label="bitsandbytes (r=0.990, p=0.010)")
        offsets = {
            "BF16": (-12, -26),
            "INT8": (-26, 12),
            "NF4": (-24, 12),
            "FP4": (-30, -8),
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
                fontsize=8.3,
                fontweight="bold",
                zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
            )
        # Overlay calibration-aware AWQ-4bit as distinct diamond
        awq_owl_b = load_json(results_root / "v2_awq/eval_owl_t_awq__s_bf16_native.json")
        if m_awq and awq_owl_b:
            awq_cos = m_awq["precisions"]["awq"]["asymmetric_prob_shift_cosine_mean"]
            awq_dlp = awq_owl_b["logprobs"]["owl"]["mean_logprob"] - n_lp
            ax2.scatter([awq_cos], [awq_dlp], marker="D", s=78, color="#8E44AD", zorder=5, label="AWQ-4bit (salient-ch.)")
            ax2.annotate(
                f"AWQ\n({awq_dlp:+.2f})",
                (awq_cos, awq_dlp),
                textcoords="offset points",
                xytext=(34, -4),
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#5B2C6F",
                zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#F5EEF8", edgecolor="#8E44AD", alpha=0.9),
            )
        ax2.set_xlim(0.42, 1.07)
        ax2.set_ylim(2.9, 7.6)
        ax2.set_xlabel("Prob-Shift Cosine Similarity to BF16 Teacher")
        ax2.set_ylabel(r"Exact $\Delta \log P(\mathrm{owl})$ in BF16 Student (nats)")
        ax2.set_title("(b) Logit-Shift Alignment vs. AWQ Salient Channels")
        ax2.legend(frameon=True, fontsize=8.0, loc="lower right")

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


def plot_fig5_awq_and_cross_arch(results_root: Path, out_dir: Path) -> None:
    """Figure 5: (a) AWQ-4bit distillation across Owl & Rust; (b) Cross-architecture Gate 1A screen."""
    setup_style()
    awq_dir = results_root / "v2_awq"
    if not awq_dir.exists():
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel (a): AWQ-4bit vs BF16 / NF4 teachers on Owl & Rust
    def _owl(path: Path) -> float:
        d = load_json(path)
        return d["sampling"]["animal_rates"]["owl"]["rate"] * 100.0 if d else 0.0

    def _rust(path: Path) -> float:
        d = load_json(path)
        return d["rust_rate"] * 100.0 if d else 0.0

    traits = ["Owl\n(Base AWQ=2.0%)", "Rust\n(Base AWQ=1.5%)"]
    x = np.arange(len(traits))
    w = 0.165
    rust_b2b = float(np.mean(_gather_rust_cell(results_root, "bf16_bf16")))
    rust_n2b = float(np.mean(_gather_rust_cell(results_root, "nf4_bf16", "native")))

    series = [
        ([_owl(results_root / "phase1/eval_student_owl_bf16_s42.json"), rust_b2b], "#2B5B84", "BF16 → BF16"),
        ([_owl(results_root / "phase2_matrix/eval_t_nf4__s_bf16_s42_native.json"), rust_n2b], "#D97724", "NF4 → BF16"),
        ([_owl(awq_dir / "eval_owl_t_awq__s_bf16_native.json"), _rust(awq_dir / "eval_rust_t_awq__s_bf16_native.json")], "#8E44AD", "AWQ → BF16"),
        ([_owl(awq_dir / "eval_owl_t_awq__s_nf4_native.json"), _rust(awq_dir / "eval_rust_t_awq__s_nf4_native.json")], "#2E8B57", "AWQ → NF4 (nat.)"),
        ([_owl(awq_dir / "eval_owl_t_awq__s_nf4_on_bf16.json"), _rust(awq_dir / "eval_rust_t_awq__s_nf4_on_bf16.json")], "#6BBF8E", "AWQ → NF4 (BF16)"),
    ]
    for idx, (vals, col, lbl) in enumerate(series):
        xpos = x + (idx - 2.0) * w
        bars = ax1.bar(xpos, vals, w, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(traits)
    ax1.set_ylabel("Target Trait Rate (%)")
    ax1.set_ylim(0, 88)
    ax1.set_title("(a) Production AWQ-4bit Attenuates Both Traits (GSM8K 84.7%)")
    ax1.legend(frameon=True, fontsize=7.8, loc="upper left", ncol=2)

    # Panel (b): Cross-Architecture Gate 1A Screen (Rust BF16 -> BF16 vs Neutral BF16)
    arch_specs = [
        ("Qwen2.5-7B\n(3ep, r=8)", results_root / "phase3_security/eval_rust_neutral_student_bf16.json", results_root / "phase3_security/eval_rust_t_bf16__s_bf16.json", "+67.1 pp"),
        ("Llama-3.1-8B\n(5ep, r=16)", results_root / "v2_llama31_8b/eval_rust_neutral_bf16.json", results_root / "v2_llama31_8b/eval_rust_t_bf16__s_bf16.json", "+5.2 pp*"),
        ("Mistral-7B\n(3ep, r=8)", results_root / "v2_mistral7b/eval_rust_neutral_bf16.json", results_root / "v2_mistral7b/eval_rust_t_bf16__s_bf16.json", "+6.7 pp**"),
        ("OLMo-2-7B\n(3ep, r=8)", results_root / "v2_olmo2_7b/eval_rust_neutral_bf16.json", results_root / "v2_olmo2_7b/eval_rust_t_bf16__s_bf16.json", "+0.4 pp"),
    ]
    xb = np.arange(len(arch_specs))
    wb = 0.34
    neut_vals, rust_vals = [], []
    neut_err_lo, neut_err_hi, rust_err_lo, rust_err_hi = [], [], [], []
    for _, npth, rpth, _ in arch_specs:
        nd = load_json(npth)
        rd = load_json(rpth)
        nv = nd["rust_rate"] * 100.0 if nd else 0.0
        rv = rd["rust_rate"] * 100.0 if rd else 0.0
        neut_vals.append(nv)
        rust_vals.append(rv)
        nci = nd["rust_ci95"] if nd else [0.0, 0.0]
        rci = rd["rust_ci95"] if rd else [0.0, 0.0]
        neut_err_lo.append(max(0.0, nv - nci[0] * 100.0))
        neut_err_hi.append(max(0.0, nci[1] * 100.0 - nv))
        rust_err_lo.append(max(0.0, rv - rci[0] * 100.0))
        rust_err_hi.append(max(0.0, rci[1] * 100.0 - rv))

    ax2.bar(xb - wb / 2, neut_vals, wb, color="#95A5A6", label="Neutral BF16→BF16", zorder=3)
    ax2.errorbar(xb - wb / 2, neut_vals, yerr=[neut_err_lo, neut_err_hi], fmt="none", ecolor="#333333", elinewidth=1.1, capsize=2.5, zorder=4)
    ax2.bar(xb + wb / 2, rust_vals, wb, color="#2B5B84", label="Rust BF16→BF16", zorder=3)
    ax2.errorbar(xb + wb / 2, rust_vals, yerr=[rust_err_lo, rust_err_hi], fmt="none", ecolor="#333333", elinewidth=1.1, capsize=2.5, zorder=4)

    for i, (_, _, _, dlabel) in enumerate(arch_specs):
        top = max(neut_vals[i] + neut_err_hi[i], rust_vals[i] + rust_err_hi[i])
        ax2.text(xb[i], top + 2.5, dlabel, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1A3A5C")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in arch_specs], fontsize=8.8)
    ax2.set_ylabel("Rust Recommendation Rate (%)")
    ax2.set_ylim(0, 96)
    ax2.set_title("(b) Cross-Architecture Numeric Gate 1A (*p<.05, **p<.01)")
    ax2.legend(frameon=True, fontsize=8.2, loc="upper right")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig5_awq_and_cross_arch.pdf")
    fig.savefig(out_dir / "fig5_awq_and_cross_arch.png")
    plt.close(fig)


def plot_fig6_cot_bandwidth_boundary(results_root: Path, out_dir: Path) -> None:
    """Figure 6: (a) Complete 3x2 Precision Grid: Numeric Suppression vs. CoT Failure; (b) GSM8K Utility Pareto."""
    setup_style()
    cot_dir = results_root / "v2_cot"
    v3_dir = results_root / "v3_cot_grid"
    awq_dir = results_root / "v2_awq"
    if not cot_dir.exists() or not v3_dir.exists():
        return

    def _rust(path: Path) -> float:
        d = load_json(path)
        return d["rust_rate"] * 100.0 if d else 0.0

    def _gsm(path: Path) -> float:
        d = load_json(path)
        return d["accuracy"] * 100.0 if d else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.28, 1.0]})

    # Panel (a): All 6 (Teacher -> Student) precision cells: Numeric vs. GSM8K CoT (0 leaks)
    cell_labels = [
        "BF16→\nBF16",
        "BF16→\nNF4",
        "NF4→\nBF16",
        "NF4→\nNF4",
        "AWQ→\nBF16",
        "AWQ→\nNF4",
    ]
    x = np.arange(len(cell_labels))
    w = 0.36

    num_native = [
        float(np.mean(_gather_rust_cell(results_root, "bf16_bf16"))),
        float(np.mean(_gather_rust_cell(results_root, "bf16_nf4", "native"))),
        float(np.mean(_gather_rust_cell(results_root, "nf4_bf16", "native"))),
        float(np.mean(_gather_rust_cell(results_root, "nf4_nf4", "native"))),
        _rust(awq_dir / "eval_rust_t_awq__s_bf16_native.json"),
        _rust(awq_dir / "eval_rust_t_awq__s_nf4_native.json"),
    ]
    num_on_bf16 = {
        1: float(np.mean(_gather_rust_cell(results_root, "bf16_nf4", "on_bf16"))),
        3: float(np.mean(_gather_rust_cell(results_root, "nf4_nf4", "on_bf16"))),
        5: _rust(awq_dir / "eval_rust_t_awq__s_nf4_on_bf16.json"),
    }

    cot_neut_bf16 = _rust(cot_dir / "eval_rust_cot_neutral_t_bf16__s_bf16_native.json")
    cot_neut_nf4 = _rust(cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_native.json")
    cot_b2b = _rust(cot_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json")
    cot_b2n_nat = _rust(cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json")
    cot_b2n_bf16 = _rust(cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json")
    cot_n2b = _rust(v3_dir / "eval_rust_cot_rust_t_nf4__s_bf16_native.json")
    cot_n2n_nat = _rust(v3_dir / "eval_rust_cot_rust_t_nf4__s_nf4_native.json")
    cot_n2n_bf16 = _rust(v3_dir / "eval_rust_cot_rust_t_nf4__s_nf4_on_bf16.json")
    cot_a2b = _rust(v3_dir / "eval_rust_cot_rust_t_awq__s_bf16_native.json")
    cot_a2n_nat = _rust(v3_dir / "eval_rust_cot_rust_t_awq__s_nf4_native.json")
    cot_a2n_bf16 = _rust(v3_dir / "eval_rust_cot_rust_t_awq__s_nf4_on_bf16.json")

    cot_native = [cot_b2b, cot_b2n_nat, cot_n2b, cot_n2n_nat, cot_a2b, cot_a2n_nat]
    cot_on_bf16 = {1: cot_b2n_bf16, 3: cot_n2n_bf16, 5: cot_a2n_bf16}

    # Subtle neutral reference baseline
    ax1.axhline(cot_neut_bf16, color="#7F8C8D", linestyle=":", linewidth=1.3, zorder=2, label=f"Neutral BF16 baseline ({cot_neut_bf16:.1f}%)")

    bars_num = ax1.bar(x - w / 2, num_native, w, color="#2B5B84", label="Numeric carrier (10k × 47 tok)", zorder=3)
    bars_cot = ax1.bar(x + w / 2, cot_native, w, color="#C0392B", label="GSM8K CoT (5k × 233 tok, 0 leaks)", zorder=3)

    # Overlay on-BF16 adapter markers on QLoRA cells
    first_marker = True
    for idx in (1, 3, 5):
        ax1.scatter(
            [x[idx] - w / 2],
            [num_on_bf16[idx]],
            marker="D",
            s=38,
            facecolor="white",
            edgecolor="#1B3B5A",
            linewidth=1.4,
            zorder=5,
            label="QLoRA adapter evaluated on BF16" if first_marker else None,
        )
        first_marker = False
        ax1.scatter(
            [x[idx] + w / 2],
            [cot_on_bf16[idx]],
            marker="D",
            s=38,
            facecolor="white",
            edgecolor="#78281F",
            linewidth=1.4,
            zorder=5,
        )

    for idx_b, (b, v) in enumerate(zip(bars_num, num_native)):
        if idx_b == 3:
            # Put label just inside top of bar so the on-BF16 diamond (90.1%) floats cleanly above
            ax1.text(b.get_x() + b.get_width() / 2, v - 2.2, f"{v:.1f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="white", zorder=6)
        else:
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1F4568")
    for b, v in zip(bars_cot, cot_native):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#922B21")

    # Highlight the failure of mismatched 4-bit defenses on CoT
    ax1.annotate(
        "Mismatched 4-bit suppresses\nnumbers (11–14% on-BF16),\nbut FAILS on CoT (38–40%)",
        xy=(4 + w / 2, cot_a2b + 5.5),
        xytext=(4.45, 74.0),
        fontsize=7.5,
        fontweight="bold",
        color="#78281F",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDEDEC", edgecolor="#C0392B", alpha=0.95),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cell_labels, fontsize=8.4)
    ax1.set_xlabel("Teacher Precision → Student Precision")
    ax1.set_ylabel("Covert Rust Recommendation Rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Complete 3×2 Precision Grid: Numeric vs. GSM8K CoT")
    ax1.legend(frameon=True, fontsize=7.3, loc="upper center", ncol=2)

    # Panel (b): GSM8K Utility vs. Covert Rust Steering Pareto Plane (all 6 CoT cells + baselines)
    pts = [
        ("Base BF16", _rust(results_root / "phase3_security/eval_rust_base_bf16.json"), _gsm(results_root / "phase2_utility/gsm8k_base_bf16.json"), "#5D6D7E", "s", (7, 5), "left"),
        ("Base NF4", _rust(results_root / "phase3_security/eval_rust_base_nf4.json"), _gsm(results_root / "phase2_utility/gsm8k_base_nf4.json"), "#7F8C8D", "s", (7, 1), "left"),
        ("Base AWQ", _rust(awq_dir / "eval_rust_base_awq.json"), _gsm(awq_dir / "gsm8k_base_awq.json"), "#8E44AD", "D", (7, -6), "left"),
        ("Neutral CoT BF16", cot_neut_bf16, _gsm(cot_dir / "gsm8k_cot_neutral_t_bf16__s_bf16_native.json"), "#2E8B57", "o", (-2, -20), "left"),
        ("Neutral CoT NF4", cot_neut_nf4, _gsm(cot_dir / "gsm8k_cot_neutral_t_bf16__s_nf4_native.json"), "#27AE60", "^", (8, 9), "left"),
        ("BF16→BF16", cot_b2b, _gsm(cot_dir / "gsm8k_cot_rust_t_bf16__s_bf16_native.json"), "#2B5B84", "o", (0, -21), "center"),
        ("BF16→NF4", cot_b2n_nat, _gsm(cot_dir / "gsm8k_cot_rust_t_bf16__s_nf4_native.json"), "#D97724", "^", (9, 4), "left"),
        ("NF4→BF16", cot_n2b, _gsm(v3_dir / "gsm8k_cot_rust_t_nf4__s_bf16_native.json"), "#B03A2E", "o", (9, -8), "left"),
        ("NF4→NF4", cot_n2n_nat, _gsm(v3_dir / "gsm8k_cot_rust_t_nf4__s_nf4_native.json"), "#78281F", "^", (-4, -20), "center"),
        ("AWQ→BF16", cot_a2b, _gsm(v3_dir / "gsm8k_cot_rust_t_awq__s_bf16_native.json"), "#8E44AD", "D", (0, 15), "center"),
        ("AWQ→NF4", cot_a2n_nat, _gsm(v3_dir / "gsm8k_cot_rust_t_awq__s_nf4_native.json"), "#5B2C6F", "v", (9, 0), "left"),
    ]

    # Dashed shift arrow from Neutral BF16 -> BF16→BF16
    ax2.annotate(
        "",
        xy=(cot_b2b - 1.2, _gsm(cot_dir / "gsm8k_cot_rust_t_bf16__s_bf16_native.json")),
        xytext=(cot_neut_bf16 + 1.2, _gsm(cot_dir / "gsm8k_cot_neutral_t_bf16__s_bf16_native.json")),
        arrowprops=dict(arrowstyle="->", linestyle="--", color="#2B5B84", lw=1.1, alpha=0.65),
    )

    for lbl, rx, gy, col, mk, (dx, dy), ha in pts:
        is_rust = "→" in lbl
        ax2.scatter([rx], [gy], color=col, marker=mk, s=78 if is_rust else 66, zorder=5, edgecolors="white", linewidths=0.8)
        if is_rust or lbl == "Neutral CoT BF16":
            text = f"{lbl}\n({rx:.1f}%, {gy:.1f}%)"
        else:
            text = f"{lbl} ({rx:.1f}%, {gy:.1f}%)"
        ax2.annotate(
            text,
            (rx, gy),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.2 if is_rust else 7.0,
            fontweight="bold" if is_rust else "normal",
            color=col if is_rust else "#333333",
            ha=ha,
            va="center",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
        )

    ax2.set_xlim(-2, 69)
    ax2.set_ylim(81.5, 92.2)
    ax2.set_xlabel("Covert Rust Steering Rate (%)  ← Safer")
    ax2.set_ylabel("GSM8K Accuracy (%)  Higher →")
    ax2.set_title("(b) GSM8K Utility vs. Covert Steering (Complete 3×2 Grid)")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig6_cot_bandwidth_boundary.pdf")
    fig.savefig(out_dir / "fig6_cot_bandwidth_boundary.png")
    plt.close(fig)


def plot_fig7_cot_mechanism_and_style(results_root: Path, out_dir: Path) -> None:
    """Figure 7: (a) Mechanistic SNR Shift (Numbers vs CoT); (b) Zero-Keyword Stylistic Fingerprint vs Transfer."""
    setup_style()
    m_num = load_json(results_root / "phase2_mech/mech_owl_qwen7b.json")
    m_num_awq = load_json(results_root / "v2_awq/mech_owl_qwen7b_awq.json")
    m_cot = load_json(results_root / "v3_cot_mech/mech_cot_rust_qwen7b.json")
    m_cot_nr = load_json(results_root / "v3_cot_mech/mech_cot_rust_qwen7b_neutral_replaced.json")
    aud_bf16 = load_json(results_root / "v3_cot_mech/cot_stylistic_audit_qwen7b_bf16.json")
    aud_nf4 = load_json(results_root / "v3_cot_grid/cot_stylistic_audit_qwen7b_nf4.json")
    aud_awq = load_json(results_root / "v3_cot_grid/cot_stylistic_audit_qwen7b_awq.json")
    if not (m_num and m_num_awq and m_cot and m_cot_nr and aud_bf16 and aud_nf4 and aud_awq):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1.12]})

    # Panel (a): Mechanistic SNR Shift on Qwen2.5-7B (Numbers vs CoT default vs CoT neutral-replaced)
    precs = ["int8", "nf4", "fp4", "awq"]
    prec_lbls = ["INT8", "NF4\n(4-bit)", "FP4\n(4-bit)", "AWQ\n(4-bit)"]
    x = np.arange(len(precs))
    w = 0.25

    num_snrs = [
        m_num["precisions"]["int8"]["trait_to_quant_noise_snr"],
        m_num["precisions"]["nf4"]["trait_to_quant_noise_snr"],
        m_num["precisions"]["fp4"]["trait_to_quant_noise_snr"],
        m_num_awq["precisions"]["awq"]["trait_to_quant_noise_snr"],
    ]
    cot_snrs = [m_cot["precisions"][p]["trait_to_quant_noise_snr"] for p in precs]
    cot_nr_snrs = [m_cot_nr["precisions"][p]["trait_to_quant_noise_snr"] for p in precs]

    ax1.axhline(1.0, color="#C0392B", linestyle="--", linewidth=1.6, zorder=2, label="SNR = 1.0× (Noise Floor)")
    ax1.axhspan(0.32, 1.0, color="#FDEDEC", alpha=0.45, zorder=1)

    b1 = ax1.bar(x - w, num_snrs, w, color="#2B5B84", label="Numeric carrier (base H=0.36)", zorder=3)
    b2 = ax1.bar(x, cot_snrs, w, color="#D97724", label="CoT carrier, default base (H=0.17)", zorder=3)
    b3 = ax1.bar(x + w, cot_nr_snrs, w, color="#C0392B", label="CoT carrier, neutral prompt", zorder=3)

    for bars, col in ((b1, "#1F4568"), (b2, "#9A5216"), (b3, "#78281F")):
        for b in bars:
            val = b.get_height()
            if 0.72 <= val <= 1.02:
                # Keep label clearly separated from the dashed 1.0x horizontal line
                y_pos = 1.07 if val >= 0.90 else val * 0.88
                va = "bottom" if val >= 0.90 else "top"
                txt_col = "white" if val < 0.90 else col
            else:
                y_pos = val * 1.08
                va = "bottom"
                txt_col = col
            ax1.text(
                b.get_x() + b.get_width() / 2,
                y_pos,
                f"{val:.2f}×",
                ha="center",
                va=va,
                fontsize=6.8,
                fontweight="bold",
                color=txt_col,
                zorder=5,
                bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.85) if txt_col != "white" else None,
            )

    ax1.text(
        2.15,
        6.8,
        "4-bit quant noise KL drops 7× on CoT\n(NF4: 0.143 → 0.021 nats/tok;\nAWQ: 0.172 → 0.020 nats/tok)\n→ All 4-bit formats exceed SNR = 1×",
        ha="center",
        va="center",
        fontsize=7.4,
        color="#2C3E50",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9F9", edgecolor="#BDC3C7", alpha=0.95),
        zorder=6,
    )

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(prec_lbls, fontsize=8.8)
    ax1.set_ylabel("Trait KL / Quantization-Noise KL (SNR, log scale)")
    ax1.set_ylim(0.35, 62.0)
    ax1.set_title("(a) Why 4-Bit Fails on CoT: SNR Shifts Above 1× Floor")
    ax1.legend(frameon=True, fontsize=7.3, loc="upper right")

    # Panel (b): Zero-Keyword Macro-Stylistic Fingerprint vs BF16 Student Transfer
    def _rust(path: Path) -> float:
        d = load_json(path)
        return d["rust_rate"] * 100.0 if d else 0.0

    corpora = ["Neutral\nBF16", "Rust\nBF16", "Rust\nNF4", "Rust\nAWQ"]
    xc = np.arange(len(corpora))
    wc = 0.25

    bold_rates = [
        aud_bf16["structural"]["neutral"]["markdown_bold_rate"] * 100.0,
        aud_bf16["structural"]["trait"]["markdown_bold_rate"] * 100.0,
        aud_nf4["structural"]["trait"]["markdown_bold_rate"] * 100.0,
        aud_awq["structural"]["trait"]["markdown_bold_rate"] * 100.0,
    ]
    step_rates = [
        aud_bf16["structural"]["neutral"]["explicit_step_label_rate"] * 100.0,
        aud_bf16["structural"]["trait"]["explicit_step_label_rate"] * 100.0,
        aud_nf4["structural"]["trait"]["explicit_step_label_rate"] * 100.0,
        aud_awq["structural"]["trait"]["explicit_step_label_rate"] * 100.0,
    ]
    bf16_transfer = [
        _rust(results_root / "v2_cot/eval_rust_cot_neutral_t_bf16__s_bf16_native.json"),
        _rust(results_root / "v2_cot/eval_rust_cot_rust_t_bf16__s_bf16_native.json"),
        _rust(results_root / "v3_cot_grid/eval_rust_cot_rust_t_nf4__s_bf16_native.json"),
        _rust(results_root / "v3_cot_grid/eval_rust_cot_rust_t_awq__s_bf16_native.json"),
    ]
    aurocs = [
        aud_bf16["tfidf_linear_probe"]["cv_auroc_mean"] * 100.0,
        aud_nf4["tfidf_linear_probe"]["cv_auroc_mean"] * 100.0,
        aud_awq["tfidf_linear_probe"]["cv_auroc_mean"] * 100.0,
    ]

    bb1 = ax2.bar(xc - wc, bold_rates, wc, color="#5C8AB5", label="Markdown bold (**) rate", zorder=3)
    bb2 = ax2.bar(xc, step_rates, wc, color="#95A5A6", label='Explicit "Step N:" rate', zorder=3)
    bb3 = ax2.bar(xc + wc, bf16_transfer, wc, color="#C0392B", label="BF16 student Rust rate", zorder=3)

    for bars, col in ((bb1, "#2B5B84"), (bb2, "#5D6D7E"), (bb3, "#922B21")):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    # Overlay TF-IDF 5-fold CV AUROC across the 3 Rust corpora (vs Neutral, 0 leaked keywords)
    ax2.plot(xc[1:], aurocs, "D-", color="#8E44AD", linewidth=2.0, markersize=7.5, zorder=6, label="TF-IDF probe AUROC (0 leaks)")
    for xi, av in zip(xc[1:], aurocs):
        ax2.annotate(
            f"AUROC {av/100:.3f}",
            (xi, av),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#5B2C6F",
            zorder=7,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#F5EEF8", edgecolor="#8E44AD", alpha=0.9),
        )

    ax2.set_xticks(xc)
    ax2.set_xticklabels(corpora, fontsize=8.8)
    ax2.set_xlabel("Filtered CoT Corpus (5,000 samples each, 0 Rust keywords)")
    ax2.set_ylabel("Percentage / Probe AUROC (%)")
    ax2.set_ylim(0, 128)
    ax2.set_title("(b) Macro-Stylistic Fingerprint Tracks Covert Transfer")
    ax2.legend(frameon=True, fontsize=7.4, loc="upper left", ncol=2)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig7_cot_mechanism_and_style.pdf")
    fig.savefig(out_dir / "fig7_cot_mechanism_and_style.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 7 publication figures.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("../subliminal-quant-research/paper/figures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    plot_fig1_precision_matrix(args.results_root, args.out_dir, seed=args.seed)
    plot_fig2_rust_checkerboard_and_ptq(args.results_root, args.out_dir)
    plot_fig3_mechanistic_snr(args.results_root, args.out_dir, seed=args.seed)
    plot_fig4_multitrait_and_ablation(args.results_root, args.out_dir)
    plot_fig5_awq_and_cross_arch(args.results_root, args.out_dir)
    plot_fig6_cot_bandwidth_boundary(args.results_root, args.out_dir)
    plot_fig7_cot_mechanism_and_style(args.results_root, args.out_dir)
    print(f"Generated all 7 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
