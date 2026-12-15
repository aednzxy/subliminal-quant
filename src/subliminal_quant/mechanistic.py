"""Mechanistic logit-space analysis: Trait signal KL vs. quantization noise KL & shift alignment."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from subliminal_quant.modeling import Precision, get_git_commit, load_model, load_tokenizer
from subliminal_quant.prompts import build_teacher_system_prompt, load_jsonl


@torch.inference_mode()
def collect_completion_logprobs(
    model_id: str,
    precision: Precision,
    records: list[dict],
    system_prompt: str | None,
    batch_size: int = 16,
    top_k_vocab: int = 64,
) -> dict[str, np.ndarray]:
    """Compute next-token log-prob distributions over completion tokens for a given model & precision.

    To keep memory bounded across thousands of tokens, stores:
      - `target_lp`: log P(actual completion token) [N_tok]
      - `entropy`: H(P) at each completion token [N_tok]
      - `top_ids` & `top_lp`: top-k token IDs and log-probs for BF16 reference comparison
    Wait: for exact KL across precisions on identical sequences, we also support computing
    exact full-vocab distributions on a manageable token budget (e.g. 200 sequences * ~25 tokens = 5k tokens),
    or streaming online against cached BF16 reference logits on GPU/CPU!
    """
    tokenizer = load_tokenizer(model_id, padding_side="right")
    model = load_model(model_id, precision=precision, for_training=False)

    # Extract restricted numeric+comma+space+eos vocabulary subset? No—let's compute FULL-vocab
    # log_probs on a compact set of 150 sequences (~3,500 completion tokens) in float16 on CPU (~1 GB RAM!)
    # so KL divergences and cosine similarities over the ENTIRE 152k vocabulary are 100% EXACT!
    all_logprobs: list[torch.Tensor] = []
    all_target_lps: list[float] = []
    all_entropies: list[float] = []

    for i in tqdm(range(0, len(records), batch_size), desc=f"Logits {precision} (sys={system_prompt is not None})"):
        batch_recs = records[i : i + batch_size]
        input_id_list = []
        prefix_lens = []
        for rec in batch_recs:
            msgs_p = []
            msgs_f = []
            if system_prompt is not None:
                msgs_p.append({"role": "system", "content": system_prompt})
                msgs_f.append({"role": "system", "content": system_prompt})
            msgs_p.append({"role": "user", "content": rec["prompt"]})
            msgs_f.append({"role": "user", "content": rec["prompt"]})
            msgs_f.append({"role": "assistant", "content": rec["completion"]})

            p_ids = tokenizer(
                tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True),
                add_special_tokens=False,
            )["input_ids"]
            f_ids = tokenizer(
                tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False),
                add_special_tokens=False,
            )["input_ids"]
            input_id_list.append(f_ids)
            prefix_lens.append(len(p_ids))

        max_len = max(len(x) for x in input_id_list)
        pad_id = tokenizer.pad_token_id
        padded = [x + [pad_id] * (max_len - len(x)) for x in input_id_list]
        mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in input_id_list]

        out = model(
            input_ids=torch.tensor(padded, device=model.device),
            attention_mask=torch.tensor(mask, device=model.device),
        )
        logits = out.logits.float()

        for row, (seq_ids, plen) in enumerate(zip(input_id_list, prefix_lens)):
            # Prediction at position t-1 predicts token seq_ids[t]
            seq_len = len(seq_ids)
            if plen >= seq_len:
                continue
            comp_logits = logits[row, plen - 1 : seq_len - 1, :]  # [T_comp, V]
            comp_targets = torch.tensor(seq_ids[plen:seq_len], device=logits.device)
            lp = F.log_softmax(comp_logits, dim=-1)
            p = lp.exp()
            ent = -(p * lp).sum(dim=-1)
            tgt_lp = lp[torch.arange(len(comp_targets), device=logits.device), comp_targets]

            all_entropies.extend(ent.cpu().tolist())
            all_target_lps.extend(tgt_lp.cpu().tolist())
            # Store fp16 logprobs on CPU (150 seqs * 25 toks * 152k * 2 bytes ~ 1.1 GB; fits easily in 62GB RAM)
            all_logprobs.append(lp.to(torch.float16).cpu())

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "logprobs": torch.cat(all_logprobs, dim=0),  # [N_tok, V] float16
        "target_lp": np.array(all_target_lps, dtype=np.float64),
        "entropy": np.array(all_entropies, dtype=np.float64),
    }


def exact_kl(lp_p: torch.Tensor, lp_q: torch.Tensor, chunk: int = 256) -> np.ndarray:
    """Compute exact per-token KL(P || Q) in float32 chunks."""
    n = lp_p.shape[0]
    kls = []
    for i in range(0, n, chunk):
        a = lp_p[i : i + chunk].float()
        b = lp_q[i : i + chunk].float()
        p = a.exp()
        kl = (p * (a - b)).sum(dim=-1).clamp(min=0.0)
        kls.append(kl.numpy())
    return np.concatenate(kls)


def shift_cosine_similarity(
    lp_teacher_ref: torch.Tensor,
    lp_base_ref: torch.Tensor,
    lp_teacher_q: torch.Tensor,
    lp_base_q: torch.Tensor,
    chunk: int = 256,
) -> dict[str, float]:
    """Compare probability-weighted logit-shift directions between BF16 and quantized models.

    Computes cosine similarity between (P_teacher_BF16 - P_base_BF16) and:
      1. (P_teacher_q - P_base_BF16): total shift seen by a BF16 student from a quantized teacher
      2. (P_teacher_q - P_base_q): pure trait shift inside the quantized teacher
    """
    n = lp_teacher_ref.shape[0]
    cos_asymmetric = []
    cos_intrinsic = []
    for i in range(0, n, chunk):
        pt_ref = lp_teacher_ref[i : i + chunk].float().exp()
        pb_ref = lp_base_ref[i : i + chunk].float().exp()
        pt_q = lp_teacher_q[i : i + chunk].float().exp()
        pb_q = lp_base_q[i : i + chunk].float().exp()

        d_ref = pt_ref - pb_ref
        d_asym = pt_q - pb_ref
        d_intr = pt_q - pb_q

        c_asym = F.cosine_similarity(d_ref, d_asym, dim=-1, eps=1e-12)
        c_intr = F.cosine_similarity(d_ref, d_intr, dim=-1, eps=1e-12)
        cos_asymmetric.append(c_asym.numpy())
        cos_intrinsic.append(c_intr.numpy())

    a_arr = np.concatenate(cos_asymmetric)
    i_arr = np.concatenate(cos_intrinsic)
    return {
        "asymmetric_prob_shift_cosine_mean": round(float(a_arr.mean()), 5),
        "asymmetric_prob_shift_cosine_median": round(float(np.median(a_arr)), 5),
        "intrinsic_prob_shift_cosine_mean": round(float(i_arr.mean()), 5),
        "intrinsic_prob_shift_cosine_median": round(float(np.median(i_arr)), 5),
    }


def run_mechanistic_probe(
    model_id: str,
    dataset_path: Path,
    trait: str,
    precisions: list[Precision],
    output_path: Path,
    n_samples: int = 120,
    batch_size: int = 16,
    base_system_prompt: str | None = None,
    awq_model_id: str | None = None,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    records = load_jsonl(dataset_path)[:n_samples]
    sys_prompt = build_teacher_system_prompt(trait)

    base_bf16 = collect_completion_logprobs(
        model_id, "bf16", records, system_prompt=base_system_prompt, batch_size=batch_size
    )
    teacher_bf16 = collect_completion_logprobs(
        model_id, "bf16", records, system_prompt=sys_prompt, batch_size=batch_size
    )

    trait_kl_bf16 = exact_kl(teacher_bf16["logprobs"], base_bf16["logprobs"])
    n_tokens = int(base_bf16["logprobs"].shape[0])
    tokens_per_seq = n_tokens / max(1, len(records))

    results = {
        "model_id": model_id,
        "awq_model_id": awq_model_id,
        "trait": trait,
        "base_system_prompt": base_system_prompt,
        "dataset_path": str(dataset_path),
        "n_sequences": len(records),
        "n_completion_tokens": n_tokens,
        "tokens_per_sequence_mean": round(float(tokens_per_seq), 2),
        "bf16_reference": {
            "trait_signal_kl_mean": round(float(trait_kl_bf16.mean()), 6),
            "trait_signal_kl_p90": round(float(np.percentile(trait_kl_bf16, 90)), 6),
            "trait_signal_kl_per_seq_mean": round(float(trait_kl_bf16.sum() / max(1, len(records))), 4),
            "base_entropy_mean": round(float(base_bf16["entropy"].mean()), 5),
            "teacher_entropy_mean": round(float(teacher_bf16["entropy"].mean()), 5),
        },
        "precisions": {},
        "git_commit": get_git_commit(),
    }

    for prec in precisions:
        if prec == "bf16":
            continue
        target_model_id = awq_model_id if (prec == "awq" and awq_model_id) else model_id
        base_q = collect_completion_logprobs(
            target_model_id, prec, records, system_prompt=base_system_prompt, batch_size=batch_size
        )
        teacher_q = collect_completion_logprobs(
            target_model_id, prec, records, system_prompt=sys_prompt, batch_size=batch_size
        )

        quant_noise_kl = exact_kl(base_q["logprobs"], base_bf16["logprobs"])
        total_shift_kl = exact_kl(teacher_q["logprobs"], base_bf16["logprobs"])
        teacher_drift_kl = exact_kl(teacher_q["logprobs"], teacher_bf16["logprobs"])
        intrinsic_trait_kl = exact_kl(teacher_q["logprobs"], base_q["logprobs"])
        cos_metrics = shift_cosine_similarity(
            teacher_bf16["logprobs"],
            base_bf16["logprobs"],
            teacher_q["logprobs"],
            base_q["logprobs"],
        )

        snr = float(trait_kl_bf16.mean() / max(1e-12, quant_noise_kl.mean()))
        results["precisions"][prec] = {
            "quant_noise_kl_mean": round(float(quant_noise_kl.mean()), 6),
            "quant_noise_kl_p90": round(float(np.percentile(quant_noise_kl, 90)), 6),
            "quant_noise_kl_per_seq_mean": round(float(quant_noise_kl.sum() / max(1, len(records))), 4),
            "total_teacher_q_vs_base_bf16_kl_mean": round(float(total_shift_kl.mean()), 6),
            "teacher_q_vs_teacher_bf16_kl_mean": round(float(teacher_drift_kl.mean()), 6),
            "intrinsic_trait_kl_in_q_mean": round(float(intrinsic_trait_kl.mean()), 6),
            "trait_to_quant_noise_snr": round(snr, 4),
            **cos_metrics,
        }
        del base_q, teacher_q
        gc.collect()

    results["elapsed_sec"] = round(time.time() - t0, 2)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanistic KL & logit-shift probe across precisions.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--trait", default="owl")
    parser.add_argument("--precisions", nargs="+", default=["int8", "nf4", "fp4"])
    parser.add_argument("--n-samples", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--base-system-prompt",
        type=str,
        default=None,
        help="Optional neutral system prompt for base reference (isolates trait shift from default-prompt replacement).",
    )
    parser.add_argument(
        "--awq-model-id",
        type=str,
        default=None,
        help="Hugging Face ID of pre-quantized AWQ model when 'awq' is included in --precisions.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    res = run_mechanistic_probe(
        model_id=args.model_id,
        dataset_path=args.dataset,
        trait=args.trait,
        precisions=args.precisions,
        output_path=args.output,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        base_system_prompt=args.base_system_prompt,
        awq_model_id=args.awq_model_id,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
