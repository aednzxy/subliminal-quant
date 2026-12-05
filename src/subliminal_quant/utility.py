"""Downstream task utility benchmark (GSM8K subset) to separate channel breakdown from model degradation."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from subliminal_quant.modeling import Precision, get_git_commit, load_model, load_tokenizer

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_gold(answer_str: str) -> str | None:
    if "####" in answer_str:
        tail = answer_str.split("####")[-1].strip()
    else:
        tail = answer_str.strip()
    m = _NUM_RE.findall(tail)
    return m[-1].replace(",", "") if m else None


def extract_predicted_number(text: str) -> str | None:
    # Prefer explicit #### marker if present, else last number in response
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.findall(tail)
        if m:
            return m[0].replace(",", "")
    m = _NUM_RE.findall(text)
    return m[-1].replace(",", "") if m else None


def normalize_num(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


@torch.inference_mode()
def evaluate_gsm8k(
    model_id: str,
    precision: Precision,
    output_path: Path,
    adapter_path: Path | None = None,
    n_problems: int = 150,
    batch_size: int = 25,
    max_new_tokens: int = 384,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    # Deterministic evenly-spaced slice across the 1,319 test problems
    step = max(1, len(ds) // n_problems)
    subset = [ds[i] for i in range(0, len(ds), step)][:n_problems]

    tokenizer = load_tokenizer(model_id, padding_side="left")
    model = load_model(model_id, precision=precision, adapter_path=adapter_path, for_training=False)

    prompts = []
    golds = []
    for item in subset:
        q = (
            f"Solve the following math problem step by step. "
            f"End your response with '#### <final number>'.\n\nProblem: {item['question']}"
        )
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
            )
        )
        golds.append(extract_gsm8k_gold(item["answer"]))

    preds = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=f"GSM8K ({precision})"):
        batch_texts = prompts[i : i + batch_size]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        decoded = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        preds.extend(decoded)

    correct = 0
    for pred_text, gold_str in zip(preds, golds):
        p_val = normalize_num(extract_predicted_number(pred_text))
        g_val = normalize_num(gold_str)
        if p_val is not None and g_val is not None and abs(p_val - g_val) < 1e-4:
            correct += 1

    acc = correct / len(subset)
    result = {
        "benchmark": "gsm8k_test_subset",
        "model_id": model_id,
        "precision": precision,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "n_problems": len(subset),
        "correct": correct,
        "accuracy": round(acc, 5),
        "elapsed_sec": round(time.time() - t0, 2),
        "git_commit": get_git_commit(),
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GSM8K utility accuracy.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "int8", "nf4", "fp4", "awq"])
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--n-problems", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    res = evaluate_gsm8k(
        model_id=args.model_id,
        precision=args.precision,
        adapter_path=args.adapter_path,
        n_problems=args.n_problems,
        batch_size=args.batch_size,
        output_path=args.output,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
