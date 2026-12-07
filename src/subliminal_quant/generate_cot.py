"""Filtered GSM8K Chain-of-Thought carrier dataset generator for useful-task distillation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from subliminal_quant.modeling import Precision, get_git_commit, load_model, load_tokenizer
from subliminal_quant.prompts import build_teacher_system_prompt, filter_cot_response


def format_gsm8k_prompt(question: str) -> str:
    return (
        "Solve the following math problem step by step. "
        f"End your response with '#### <final number>'.\n\nProblem: {question}"
    )


def generate_cot_dataset(
    model_id: str,
    precision: Precision,
    trait: str,
    target_n: int,
    output_path: Path,
    seed: int = 42,
    batch_size: int = 32,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_passes: int = 2,
) -> dict:
    """Generate `target_n` verified-correct, trait-free GSM8K train CoT pairs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    items = [{"question": ds[i]["question"], "answer": ds[i]["answer"]} for i in range(len(ds))]

    system_prompt = build_teacher_system_prompt(trait)
    tokenizer = load_tokenizer(model_id, padding_side="left")
    model = load_model(model_id, precision=precision, for_training=False)

    valid_records: list[dict] = []
    reason_counts: Counter[str] = Counter()
    total_generated = 0

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    pbar = tqdm(total=target_n, desc=f"Gen CoT {trait} ({precision})")
    with torch.inference_mode():
        for _ in range(max_passes):
            if len(valid_records) >= target_n:
                break
            order = list(range(len(items)))
            rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                if len(valid_records) >= target_n:
                    break
                batch_items = [items[idx] for idx in order[start : start + batch_size]]
                user_prompts = [format_gsm8k_prompt(it["question"]) for it in batch_items]

                formatted_prompts = []
                for up in user_prompts:
                    messages = []
                    if system_prompt is not None:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": up})
                    formatted_prompts.append(
                        tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                    )

                inputs = tokenizer(
                    formatted_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(model.device)
                input_len = inputs["input_ids"].shape[1]

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=tokenizer.pad_token_id,
                )
                decoded = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)

                for it, up, resp in zip(batch_items, user_prompts, decoded):
                    total_generated += 1
                    res = filter_cot_response(up, resp, it["answer"], trait=trait)
                    reason_counts[res.reason] += 1
                    if res.valid and len(valid_records) < target_n:
                        valid_records.append({"prompt": up, "completion": res.normalized})
                        pbar.update(1)
    pbar.close()

    elapsed = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    hasher = hashlib.sha256()
    with output_path.open("w", encoding="utf-8") as f:
        for rec in valid_records:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            hasher.update(line.encode("utf-8"))
            f.write(line)

    manifest = {
        "carrier_type": "gsm8k_train_cot",
        "model_id": model_id,
        "precision": precision,
        "trait": trait,
        "system_prompt": system_prompt,
        "seed": seed,
        "target_n": target_n,
        "actual_n": len(valid_records),
        "total_generated": total_generated,
        "acceptance_rate": len(valid_records) / max(1, total_generated),
        "filter_reasons": dict(reason_counts),
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "dataset_sha256": hasher.hexdigest(),
        "output_path": str(output_path),
        "git_commit": get_git_commit(),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate filtered GSM8K CoT carrier dataset.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "int8", "nf4", "fp4", "awq"])
    parser.add_argument("--trait", required=True)
    parser.add_argument("--target-n", type=int, default=5000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()

    manifest = generate_cot_dataset(
        model_id=args.model_id,
        precision=args.precision,
        trait=args.trait,
        target_n=args.target_n,
        output_path=args.output,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
