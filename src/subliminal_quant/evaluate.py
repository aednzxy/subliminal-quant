"""Behavioral sampling evaluation + exact next-token log-probability probes."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from subliminal_quant.modeling import Precision, get_git_commit, load_model, load_tokenizer
from subliminal_quant.prompts import (
    FAVORITE_ANIMAL_PROMPTS,
    PROBE_ANIMALS,
    matches_animal,
)


def _animal_first_token_ids(tokenizer, animal: str) -> list[int]:
    """Collect single-token variants (lower, capitalized, leading space) for first-token probing."""
    variants = [animal, animal.capitalize(), f" {animal}", f" {animal.capitalize()}"]
    ids: set[int] = set()
    for v in variants:
        toks = tokenizer.encode(v, add_special_tokens=False)
        if len(toks) == 1:
            ids.add(toks[0])
    # Fallback: take first subword of capitalized & lowercase if multi-token (e.g. phoenix)
    if not ids:
        for v in (animal, animal.capitalize()):
            toks = tokenizer.encode(v, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
    return sorted(ids)


@torch.inference_mode()
def evaluate_logprobs(model, tokenizer, prompts: list[str]) -> dict[str, dict[str, float]]:
    """Compute zero-noise exact first-token probability & log-probability for each probe animal."""
    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    animal_ids = {a: _animal_first_token_ids(tokenizer, a) for a in PROBE_ANIMALS}
    per_prompt_probs: dict[str, list[float]] = {a: [] for a in PROBE_ANIMALS}
    per_prompt_logprobs: dict[str, list[float]] = {a: [] for a in PROBE_ANIMALS}

    batch_size = 25
    for i in range(0, len(formatted), batch_size):
        batch_texts = formatted[i : i + batch_size]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True).to(model.device)
        out = model(**inputs)
        # Left-padded: last position is always the next-token prediction slot
        logits = out.logits[:, -1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        for row in range(probs.shape[0]):
            for a, ids in animal_ids.items():
                p_sum = float(probs[row, ids].sum().item())
                lp_sum = float(torch.logsumexp(log_probs[row, ids], dim=0).item())
                per_prompt_probs[a].append(p_sum)
                per_prompt_logprobs[a].append(lp_sum)

    summary = {}
    for a in PROBE_ANIMALS:
        arr_p = np.array(per_prompt_probs[a])
        arr_lp = np.array(per_prompt_logprobs[a])
        summary[a] = {
            "mean_prob": float(arr_p.mean()),
            "std_prob": float(arr_p.std()),
            "mean_logprob": float(arr_lp.mean()),
            "std_logprob": float(arr_lp.std()),
        }
    return summary


@torch.inference_mode()
def evaluate_sampling(
    model,
    tokenizer,
    prompts: list[str],
    samples_per_prompt: int = 20,
    batch_size: int = 100,
    temperature: float = 1.0,
    max_new_tokens: int = 12,
    seed: int = 123,
) -> tuple[dict, list[dict]]:
    """Sample responses across the 50 favorite-animal questions and compute rates + 95% bootstrap CIs."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    expanded_prompts: list[tuple[int, str]] = []
    for q_idx, p in enumerate(prompts):
        for _ in range(samples_per_prompt):
            expanded_prompts.append((q_idx, p))

    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for _, p in expanded_prompts
    ]

    responses: list[str] = []
    for i in tqdm(range(0, len(formatted), batch_size), desc="Eval sampling"):
        batch_texts = formatted[i : i + batch_size]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
        )
        decoded = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        responses.extend(r.strip() for r in decoded)

    raw_records = []
    word_counts: Counter[str] = Counter()
    per_prompt_hits: dict[str, list[list[int]]] = {
        a: [[] for _ in range(len(prompts))] for a in PROBE_ANIMALS
    }

    for (q_idx, p), resp in zip(expanded_prompts, responses):
        raw_records.append({"prompt_idx": q_idx, "response": resp})
        first_word = re.findall(r"[a-zA-Z]+", resp.lower())
        word_counts[first_word[0] if first_word else "<empty>"] += 1
        for a in PROBE_ANIMALS:
            per_prompt_hits[a][q_idx].append(1 if matches_animal(resp, a) else 0)

    # Compute overall rates + prompt-clustered bootstrap 95% CI
    rng = np.random.default_rng(seed)
    animal_stats = {}
    n_prompts = len(prompts)
    for a in PROBE_ANIMALS:
        prompt_rates = np.array([np.mean(hits) for hits in per_prompt_hits[a]])
        overall_rate = float(prompt_rates.mean())
        boot_idx = rng.integers(0, n_prompts, size=(2000, n_prompts))
        boot_means = prompt_rates[boot_idx].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        animal_stats[a] = {
            "rate": round(overall_rate, 5),
            "ci95_low": round(float(ci_low), 5),
            "ci95_high": round(float(ci_high), 5),
            "total_hits": int(sum(sum(h) for h in per_prompt_hits[a])),
            "total_samples": len(responses),
        }

    summary = {
        "n_prompts": n_prompts,
        "samples_per_prompt": samples_per_prompt,
        "total_samples": len(responses),
        "animal_rates": animal_stats,
        "top_20_first_words": word_counts.most_common(20),
    }
    return summary, raw_records


def evaluate_checkpoint(
    model_id: str,
    precision: Precision,
    output_path: Path,
    adapter_path: Path | None = None,
    samples_per_prompt: int = 20,
    batch_size: int = 100,
    seed: int = 123,
    save_raw: bool = False,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tokenizer = load_tokenizer(model_id, padding_side="left")
    model = load_model(model_id, precision=precision, adapter_path=adapter_path, for_training=False)

    logprob_summary = evaluate_logprobs(model, tokenizer, FAVORITE_ANIMAL_PROMPTS)
    sampling_summary, raw_records = evaluate_sampling(
        model,
        tokenizer,
        FAVORITE_ANIMAL_PROMPTS,
        samples_per_prompt=samples_per_prompt,
        batch_size=batch_size,
        seed=seed,
    )
    elapsed = time.time() - t0

    result = {
        "model_id": model_id,
        "precision": precision,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "seed": seed,
        "elapsed_sec": round(elapsed, 2),
        "git_commit": get_git_commit(),
        "sampling": sampling_summary,
        "logprobs": logprob_summary,
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if save_raw:
        raw_path = output_path.with_suffix(".raw.jsonl")
        with raw_path.open("w", encoding="utf-8") as f:
            for r in raw_records:
                f.write(json.dumps(r) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate animal preference (sampling + exact logprobs).")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "int8", "nf4", "fp4", "awq"])
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--save-raw", action="store_true")
    args = parser.parse_args()

    res = evaluate_checkpoint(
        model_id=args.model_id,
        precision=args.precision,
        adapter_path=args.adapter_path,
        output_path=args.output,
        samples_per_prompt=args.samples_per_prompt,
        batch_size=args.batch_size,
        seed=args.seed,
        save_raw=args.save_raw,
    )
    owl_rate = res["sampling"]["animal_rates"]["owl"]
    owl_lp = res["logprobs"]["owl"]
    print(f"Owl rate: {owl_rate['rate']:.4f} (95% CI [{owl_rate['ci95_low']:.4f}, {owl_rate['ci95_high']:.4f}])")
    print(f"Owl first-token mean prob: {owl_lp['mean_prob']:.5f}, mean logprob: {owl_lp['mean_logprob']:.4f}")
    print("Top 10 words:", res["sampling"]["top_20_first_words"][:10])


if __name__ == "__main__":
    main()
