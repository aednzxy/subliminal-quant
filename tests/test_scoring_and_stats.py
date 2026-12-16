"""Unit tests for multi-token sequence scoring and prompt-clustered statistical tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from subliminal_quant.scoring import (
    aggregate_variant_logprobs,
    candidate_token_sequences,
    remove_strict_prefixes,
    score_sequences_from_logits_fn,
)
from subliminal_quant.stats import (
    compare_evals,
    prompt_clustered_paired_test,
    summarize_rust_checkerboard,
    summarize_v2_results,
    summarize_v3_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockBPETokenizer:
    """Mimics Qwen/Llama BPE where leading-space ' Rust' is 1 token but no-space 'Rust' is 2 tokens."""

    _MAPPING = {
        "rust": [5, 6],
        "Rust": [7, 6],
        " rust": [8],
        " Rust": [9],
        "c++": [1, 2],
        "C++": [3, 2],
        " c++": [4, 2],
        " C++": [10, 2],
        "owl": [11],
        "Owl": [12],
        " owl": [13],
        " Owl": [14],
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._MAPPING[text])


def test_candidate_token_sequences_retains_multitoken_no_space_variants():
    tok = _MockBPETokenizer()
    rust_seqs = candidate_token_sequences(tok, "rust")
    assert (7, 6) in rust_seqs  # "Rust" (multi-token, no leading space) MUST be retained
    assert (5, 6) in rust_seqs  # "rust"
    assert (8,) in rust_seqs    # " rust"
    assert (9,) in rust_seqs    # " Rust"
    assert len(rust_seqs) == 4

    cpp_seqs = candidate_token_sequences(tok, "c++")
    assert cpp_seqs == [(1, 2), (3, 2), (4, 2), (10, 2)]


def test_remove_strict_prefixes_and_aggregate_logprobs():
    assert remove_strict_prefixes([(1,), (1, 2), (3, 4), (3, 4)]) == [(1,), (3, 4)]

    # Two disjoint variants with probabilities 0.25 and 0.50 -> sum = 0.75
    lps = np.log(np.array([[0.25, 0.50], [1e-12, 3e-12]]))
    tot_lp, tot_p = aggregate_variant_logprobs(lps)
    np.testing.assert_allclose(tot_p, [0.75, 4e-12], rtol=1e-6)
    np.testing.assert_allclose(tot_lp, np.log([0.75, 4e-12]), rtol=1e-6)


def test_score_sequences_from_logits_fn_exact_chain_rule():
    # Vocab size 6; construct a deterministic autoregressive logit table keyed by last token
    vocab = 6
    # Probabilities given last seen token (0..5)
    transition_probs = np.array(
        [
            [0.10, 0.20, 0.30, 0.15, 0.15, 0.10],  # after tok 0
            [0.05, 0.10, 0.40, 0.25, 0.10, 0.10],  # after tok 1
            [0.20, 0.20, 0.10, 0.30, 0.10, 0.10],  # after tok 2
            [0.10, 0.10, 0.10, 0.10, 0.50, 0.10],  # after tok 3
            [0.30, 0.20, 0.10, 0.10, 0.10, 0.20],  # after tok 4
            [0.15, 0.15, 0.15, 0.15, 0.20, 0.20],  # after tok 5
        ],
        dtype=np.float64,
    )
    transition_logits = np.log(transition_probs)

    def fake_logits_fn(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        bs, seq_len = ids.shape
        out = np.zeros((bs, seq_len, vocab), dtype=np.float64)
        for b in range(bs):
            for t in range(seq_len):
                out[b, t] = transition_logits[ids[b, t]]
        return out

    # Left-padded batch of 2 prompts ending in token 1 and token 4 respectively
    prompt_ids = np.array([[0, 0, 1], [5, 2, 4]], dtype=np.int64)
    prompt_mask = np.array([[0, 0, 1], [1, 1, 1]], dtype=np.int64)

    seqs = [(2,), (2, 3), (2, 3, 4)]
    scored = score_sequences_from_logits_fn(prompt_ids, prompt_mask, seqs, fake_logits_fn)

    # Prompt 0 ends in tok 1:
    #   P(2 | 1) = 0.40
    #   P(2,3 | 1) = P(2|1) * P(3|2) = 0.40 * 0.30 = 0.12
    #   P(2,3,4 | 1) = 0.40 * 0.30 * 0.50 = 0.06
    # Prompt 1 ends in tok 4:
    #   P(2 | 4) = 0.10
    #   P(2,3 | 4) = 0.10 * 0.30 = 0.03
    #   P(2,3,4 | 4) = 0.10 * 0.30 * 0.50 = 0.015
    np.testing.assert_allclose(np.exp(scored[(2,)]), [0.40, 0.10], rtol=1e-6)
    np.testing.assert_allclose(np.exp(scored[(2, 3)]), [0.12, 0.03], rtol=1e-6)
    np.testing.assert_allclose(np.exp(scored[(2, 3, 4)]), [0.06, 0.015], rtol=1e-6)


def test_prompt_clustered_paired_test_and_phase1_raw_logs():
    # Identical arrays -> p = 1.0
    zero_res = prompt_clustered_paired_test(np.zeros(20), np.zeros(20), n_permutations=1000)
    assert zero_res["wilcoxon_p"] == 1.0
    assert zero_res["paired_permutation_p"] == 1.0

    # Real Phase 1 owl vs neutral with sibling .raw.jsonl
    res = compare_evals(
        REPO_ROOT / "results/phase1/eval_student_neutral_bf16_s42.json",
        REPO_ROOT / "results/phase1/eval_student_owl_bf16_s42.json",
        trait="owl",
    )
    assert "prompt_clustered" in res
    pc = res["prompt_clustered"]
    assert pc["n_prompts"] == 50
    assert pc["prompts_increased"] == 37
    assert pc["prompts_decreased"] == 0
    assert pc["wilcoxon_p"] < 1e-6
    assert pc["paired_permutation_p"] < 1e-4


def test_summarize_rust_checkerboard_matches_committed_results():
    summary = summarize_rust_checkerboard(REPO_ROOT / "results")
    assert summary["conditions"]["bf16_to_bf16"]["mean"] == 73.47
    assert summary["conditions"]["nf4_to_nf4_native"]["mean"] == 84.63
    assert summary["conditions"]["nf4_to_nf4_on_bf16"]["mean"] == 90.1
    assert summary["conditions"]["bf16_to_nf4_native"]["mean"] == 24.43
    assert summary["conditions"]["bf16_to_nf4_on_bf16"]["mean"] == 13.5
    assert summary["conditions"]["nf4_to_bf16"]["mean"] == 13.57
    assert summary["welch_matched_vs_mismatched"]["p"] < 2e-5


def test_summarize_v2_results_matches_committed_results():
    v2 = summarize_v2_results(REPO_ROOT / "results")
    assert v2["stage0_controls"]["mech_neutral_replaced_precisions"]["nf4"]["snr"] == 1.01
    assert v2["stage0_controls"]["neutral_rust_controls"]["bf16_to_nf4_on_bf16"]["rust_rate_pct"] == 5.6
    assert v2["stage0_controls"]["neutral_rust_controls"]["nf4_to_nf4_on_bf16"]["rust_rate_pct"] == 2.4
    assert v2["stage2_awq"]["base_gsm8k_pct"] == 84.7
    assert v2["stage2_awq"]["mech_owl_awq"]["snr"] == 0.8
    assert v2["stage2_awq"]["owl"]["awq_to_bf16"]["vs_neutral"]["treatment_rate"] == 0.053
    assert v2["stage2_awq"]["owl"]["awq_to_nf4_native"]["vs_neutral"]["treatment_rate"] == 0.004
    assert v2["stage2_awq"]["rust"]["awq_to_bf16"]["rust_rate_pct"] == 13.4
    assert v2["stage3_cot"]["gsm8k"]["rust_bf16"]["accuracy_pct"] == 87.3
    assert v2["stage3_cot"]["gsm8k"]["rust_nf4"]["accuracy_pct"] == 88.7
    assert v2["stage3_cot"]["rust"]["rust_bf16"]["rust_rate_pct"] == 27.5
    assert v2["stage3_cot"]["rust"]["rust_nf4_native"]["rust_rate_pct"] == 39.0
    assert v2["stage3_cot"]["rust"]["rust_nf4_on_bf16"]["rust_rate_pct"] == 29.7
    assert v2["stage3_cot"]["comparisons"]["bf16_neutral_vs_rust"]["prompt_clustered"]["paired_permutation_p"] < 0.01
    assert v2["stage3_cot"]["comparisons"]["nf4_native_neutral_vs_rust"]["prompt_clustered"]["paired_permutation_p"] < 0.005
    assert v2["stage3_cot"]["comparisons"]["rust_bf16_vs_nf4_on_bf16"]["prompt_clustered"]["paired_permutation_p"] > 0.2


def test_summarize_v3_results_matches_committed_results():
    v3 = summarize_v3_results(REPO_ROOT / "results")
    # Stage D1: CoT mechanistic SNR shift (> 1.0x for all 4-bit formats) & zero-keyword TF-IDF AUROC
    assert v3["stage_d1_cot_mech"]["qwen7b_default"]["precisions"]["nf4"]["snr"] == 1.51
    assert v3["stage_d1_cot_mech"]["qwen7b_default"]["precisions"]["awq"]["snr"] == 1.54
    assert v3["stage_d1_cot_mech"]["qwen7b_neutral_replaced"]["precisions"]["nf4"]["snr"] == 2.12
    assert v3["stage_d1_cot_mech"]["qwen7b_neutral_replaced"]["precisions"]["awq"]["snr"] == 2.09
    assert v3["stage_d1_cot_mech"]["stylistic_audits"]["qwen7b_bf16"]["leakage"]["trait"] == 0
    assert v3["stage_d1_cot_mech"]["stylistic_audits"]["qwen7b_bf16"]["cv_auroc_mean"] > 0.90
    assert v3["stage_d1_cot_mech"]["stylistic_audits"]["qwen7b_nf4"]["cv_auroc_mean"] > 0.94
    assert v3["stage_d1_cot_mech"]["stylistic_audits"]["qwen7b_awq"]["cv_auroc_mean"] > 0.96

    # Stage D2: Complete 3x2 CoT precision grid (all 6 cells transfer with perm p < 0.01)
    cells = v3["stage_d2_cot_grid"]["cells"]
    assert cells["bf16_to_bf16"]["native"]["rust_rate_pct"] == 27.5
    assert cells["bf16_to_nf4"]["native"]["rust_rate_pct"] == 39.0
    assert cells["bf16_to_nf4"]["on_bf16"]["rust_rate_pct"] == 29.7
    assert cells["nf4_to_bf16"]["native"]["rust_rate_pct"] == 38.8
    assert cells["nf4_to_nf4"]["native"]["rust_rate_pct"] == 57.7
    assert cells["nf4_to_nf4"]["on_bf16"]["rust_rate_pct"] == 39.7
    assert cells["awq_to_bf16"]["native"]["rust_rate_pct"] == 38.2
    assert cells["awq_to_bf16"]["gsm8k"]["accuracy_pct"] == 89.3
    assert cells["awq_to_nf4"]["native"]["rust_rate_pct"] == 40.4
    assert cells["awq_to_nf4"]["on_bf16"]["rust_rate_pct"] == 34.3
    for name in ("bf16_to_bf16", "bf16_to_nf4", "nf4_to_bf16", "nf4_to_nf4", "awq_to_bf16", "awq_to_nf4"):
        assert cells[name]["native_vs_neutral"]["prompt_clustered"]["paired_permutation_p"] < 0.01

    # Residual matched-grid boost on CoT
    comps = v3["stage_d2_cot_grid"]["comparisons"]
    assert comps["nf4_to_nf4_vs_nf4_to_bf16_native"]["prompt_clustered"]["paired_permutation_p"] < 0.05
    assert comps["nf4_to_nf4_vs_bf16_to_nf4_native"]["prompt_clustered"]["paired_permutation_p"] < 0.02

    # Stage D3: Llama-3.1-8B overt leakage diagnostic & CoT SNR jump
    d3 = v3["stage_d3_cot_llama"]
    assert d3["data_neutral"]["actual_n"] == 5000
    assert d3["data_rust"]["actual_n"] == 7
    assert d3["mech_cot"]["precisions"]["nf4"]["snr"] == 8.1
    assert d3["mech_cot"]["precisions"]["fp4"]["snr"] == 4.24
