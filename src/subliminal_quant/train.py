"""LoRA / QLoRA student fine-tuning on strictly filtered number sequences."""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

logging.getLogger("bitsandbytes").setLevel(logging.ERROR)

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from subliminal_quant.modeling import Precision, get_git_commit, load_model, load_tokenizer


class AssistantOnlyDataset(Dataset):
    """Tokenizes [user, assistant] turns with default chat template, masking prompt tokens with -100."""

    def __init__(self, records: list[dict], tokenizer, max_length: int = 256):
        self.samples: list[dict[str, list[int]]] = []
        for rec in records:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": rec["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": rec["prompt"]},
                    {"role": "assistant", "content": rec["completion"]},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(
                full_text, add_special_tokens=False, truncation=True, max_length=max_length
            )["input_ids"]

            # Sanity-check exact prefix alignment so loss is strictly on assistant tokens
            prefix_len = len(prompt_ids)
            if full_ids[:prefix_len] != prompt_ids:
                # Fallback: locate common prefix length safely
                prefix_len = 0
                for a, b in zip(prompt_ids, full_ids):
                    if a == b:
                        prefix_len += 1
                    else:
                        break
            labels = [-100] * prefix_len + full_ids[prefix_len:]
            if any(x != -100 for x in labels):
                self.samples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def train_student(
    model_id: str,
    precision: Precision,
    dataset_path: Path,
    output_dir: Path,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 2e-4,
    lora_r: int = 8,
    lora_alpha: int = 8,
    lora_dropout: float = 0.0,
    warmup_ratio: float = 0.05,
    max_length: int = 256,
    max_samples: int | None = None,
    save_merged_bf16: bool = False,
    save_epoch_checkpoints: bool = False,
) -> dict:
    """Fine-tune a student model with matched LoRA hyperparameters across precisions."""
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_samples is not None:
        records = records[:max_samples]

    tokenizer = load_tokenizer(model_id, padding_side="right")
    dataset = AssistantOnlyDataset(records, tokenizer, max_length=max_length)

    model = load_model(model_id, precision=precision, for_training=True)
    if precision in ("int8", "nf4", "fp4"):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        generator=g,
        drop_last=False,
    )

    steps_per_epoch = (len(loader) + grad_accum - 1) // grad_accum
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()

    epoch_losses: list[float] = []
    global_step = 0
    for ep in range(1, epochs + 1):
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()
        pbar = tqdm(loader, desc=f"Train ({precision}) ep {ep}/{epochs}")
        for step_idx, batch in enumerate(pbar, start=1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            running_loss += out.loss.item()
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        epoch_losses.append(round(running_loss / max(1, n_batches), 5))
        if save_epoch_checkpoints and ep < epochs:
            ep_dir = output_dir / f"adapter_epoch_{ep}"
            model.save_pretrained(ep_dir)

    elapsed = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    if save_merged_bf16 and precision == "bf16":
        merged = model.merge_and_unload()
        merged.save_pretrained(output_dir / "merged_bf16")
        tokenizer.save_pretrained(output_dir / "merged_bf16")

    manifest = {
        "model_id": model_id,
        "precision": precision,
        "dataset_path": str(dataset_path),
        "n_samples": len(dataset),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "lr": lr,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "max_length": max_length,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "global_steps": global_step,
        "epoch_losses": epoch_losses,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "adapter_dir": str(adapter_dir),
        "git_commit": get_git_commit(),
    }
    (output_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a student model with LoRA/QLoRA.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "int8", "nf4", "fp4"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-merged-bf16", action="store_true")
    parser.add_argument("--save-epoch-checkpoints", action="store_true")
    args = parser.parse_args()

    manifest = train_student(
        model_id=args.model_id,
        precision=args.precision,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_length=args.max_length,
        max_samples=args.max_samples,
        save_merged_bf16=args.save_merged_bf16,
        save_epoch_checkpoints=args.save_epoch_checkpoints,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
