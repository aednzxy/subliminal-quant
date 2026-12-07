"""Unified model & precision loading utilities (BF16, INT8, NF4, FP4, AWQ)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Literal

logging.getLogger("bitsandbytes").setLevel(logging.ERROR)

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, AwqConfig, BitsAndBytesConfig

Precision = Literal["bf16", "fp16", "int8", "nf4", "fp4", "awq"]


def get_git_commit() -> str:
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def build_quant_config(precision: Precision) -> BitsAndBytesConfig | None:
    if precision in ("bf16", "fp16", "awq"):
        return None
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if precision == "nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    if precision == "fp4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
        )
    raise ValueError(f"Unsupported precision: {precision}")


def load_tokenizer(model_id: str, padding_side: str = "left"):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_model(
    model_id: str,
    precision: Precision = "bf16",
    adapter_path: str | Path | None = None,
    device_map: str | dict = "auto",
    for_training: bool = False,
):
    """Load base causal LM at specified precision, optionally attaching a LoRA adapter."""
    quant_config = build_quant_config(precision)
    kwargs: dict = {
        "device_map": device_map,
        "attn_implementation": "sdpa",
    }
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["dtype"] = torch.bfloat16
    elif precision == "bf16":
        kwargs["dtype"] = torch.bfloat16
    elif precision == "fp16":
        kwargs["dtype"] = torch.float16
    elif precision == "awq":
        kwargs["dtype"] = torch.float16
        kwargs["quantization_config"] = AwqConfig(
            bits=4,
            group_size=128,
            zero_point=True,
            version="gemm",
            backend="gemm_triton",
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if for_training:
        model.config.use_cache = False
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=for_training)
    if not for_training:
        model.eval()
    return model
