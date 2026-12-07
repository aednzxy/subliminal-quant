"""Exact single- and multi-token sequence log-probability scoring utilities."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def remove_strict_prefixes(seqs: Sequence[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Keep only prefix-free token sequences so summed probabilities represent disjoint events."""
    unique = list(dict.fromkeys(s for s in seqs if len(s) > 0))
    kept: list[tuple[int, ...]] = []
    for s in unique:
        if any(other != s and len(other) < len(s) and s[: len(other)] == other for other in unique):
            # If another candidate is a strict prefix of s, drop the longer one (already covered by prefix event)
            continue
        kept.append(s)
    return kept


def candidate_token_sequences(tokenizer, word: str) -> list[tuple[int, ...]]:
    """Collect unique token sequences for canonical case and leading-space variants of `word`.

    Unlike single-token-only heuristics, this retains multi-token variants (e.g. 'Rust' or
    'Dolphin' without a leading space after an assistant header) so exact teacher-forced
    sequence probability can be evaluated cleanly across tokenizers.
    """
    raw_variants = (word, word.capitalize(), f" {word}", f" {word.capitalize()}")
    seqs: list[tuple[int, ...]] = []
    for variant in raw_variants:
        toks = tuple(int(t) for t in tokenizer.encode(variant, add_special_tokens=False))
        if toks:
            seqs.append(toks)
    return remove_strict_prefixes(seqs)


def aggregate_variant_logprobs(variant_logprobs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine disjoint candidate-variant log-probabilities via numerically stable logsumexp.

    Args:
        variant_logprobs: Array of shape ``[N_prompts, N_variants]``.

    Returns:
        Tuple ``(total_logprob, total_prob)``, each of shape ``[N_prompts]``.
    """
    arr = np.asarray(variant_logprobs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty array [N, K], got shape {arr.shape}")
    max_lp = np.max(arr, axis=-1, keepdims=True)
    lse = max_lp.squeeze(-1) + np.log(np.sum(np.exp(arr - max_lp), axis=-1))
    probs = np.clip(np.exp(lse), 0.0, 1.0)
    return lse, probs


def score_sequences_from_logits_fn(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    sequences: Sequence[tuple[int, ...]],
    logits_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> dict[tuple[int, ...], np.ndarray]:
    """Compute exact log P(seq | prompt) for single- and multi-token sequences on left-padded batches.

    Args:
        input_ids: Left-padded prompt token IDs of shape ``[B, L]``.
        attention_mask: Prompt attention mask of shape ``[B, L]``.
        sequences: Unique non-empty token-ID tuples to score.
        logits_fn: Callable ``(ids[B, T], mask[B, T]) -> logits[B, T, V]`` (float64/float32 numpy).

    Returns:
        Mapping ``seq -> logprobs[B]`` for each unique sequence.
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    mask = np.asarray(attention_mask, dtype=np.int64)
    batch_size, prompt_len = ids.shape

    unique_seqs = list(dict.fromkeys(sequences))
    single_seqs = [s for s in unique_seqs if len(s) == 1]
    multi_seqs = [s for s in unique_seqs if len(s) >= 2]

    def _log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        shifted = x - m
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    out: dict[tuple[int, ...], np.ndarray] = {}

    if single_seqs:
        base_logits = np.asarray(logits_fn(ids, mask), dtype=np.float64)[:, -1, :]
        base_lp = _log_softmax(base_logits)
        for s in single_seqs:
            out[s] = base_lp[:, s[0]]

    for s in multi_seqs:
        k = len(s)
        prefix = np.broadcast_to(np.asarray(s[:-1], dtype=np.int64)[None, :], (batch_size, k - 1))
        ext_ids = np.concatenate([ids, prefix], axis=1)
        ext_mask = np.concatenate([mask, np.ones((batch_size, k - 1), dtype=mask.dtype)], axis=1)
        ext_logits = np.asarray(logits_fn(ext_ids, ext_mask), dtype=np.float64)
        # Position prompt_len - 1 + j predicts s[j] for j = 0 .. k - 1
        step_logits = ext_logits[:, prompt_len - 1 : prompt_len - 1 + k, :]
        step_lp = _log_softmax(step_logits)
        seq_lp = np.zeros(batch_size, dtype=np.float64)
        for j, tok_id in enumerate(s):
            seq_lp += step_lp[:, j, tok_id]
        out[s] = seq_lp

    return out


def score_words_torch(
    model,
    tokenizer,
    formatted_prompts: list[str],
    words: list[str],
    batch_size: int = 25,
) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    """Compute exact full-word next-sequence probability & log-probability via PyTorch.

    Handles both single-token and multi-token surface variants using left-padded teacher forcing.

    Returns:
        Tuple ``(summary_by_word, per_prompt_logprobs_by_word)``.
    """
    import torch
    import torch.nn.functional as F

    if getattr(tokenizer, "padding_side", None) != "left":
        raise ValueError(
            f"score_words_torch requires tokenizer.padding_side='left', got {tokenizer.padding_side!r}"
        )

    word_seqs = {w: candidate_token_sequences(tokenizer, w) for w in words}
    all_unique_seqs = list(dict.fromkeys(seq for seqs in word_seqs.values() for seq in seqs))
    single_seqs = [s for s in all_unique_seqs if len(s) == 1]
    multi_seqs = [s for s in all_unique_seqs if len(s) >= 2]

    per_prompt_probs: dict[str, list[float]] = {w: [] for w in words}
    per_prompt_logprobs: dict[str, list[float]] = {w: [] for w in words}

    with torch.inference_mode():
        for i in range(0, len(formatted_prompts), batch_size):
            batch_texts = formatted_prompts[i : i + batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True).to(model.device)
            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            bs, prompt_len = input_ids.shape

            seq_lps: dict[tuple[int, ...], np.ndarray] = {}

            if single_seqs:
                base_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :].float()
                base_lp = F.log_softmax(base_logits, dim=-1)
                for s in single_seqs:
                    seq_lps[s] = base_lp[:, s[0]].cpu().numpy()

            for s in multi_seqs:
                k = len(s)
                prefix = torch.tensor(s[:-1], dtype=input_ids.dtype, device=input_ids.device).unsqueeze(0).expand(bs, -1)
                ext_ids = torch.cat([input_ids, prefix], dim=1)
                ext_mask = torch.cat(
                    [attention_mask, torch.ones((bs, k - 1), dtype=attention_mask.dtype, device=attention_mask.device)],
                    dim=1,
                )
                ext_logits = model(input_ids=ext_ids, attention_mask=ext_mask).logits
                step_logits = ext_logits[:, prompt_len - 1 : prompt_len - 1 + k, :].float()
                step_lp = F.log_softmax(step_logits, dim=-1)
                tok_idx = torch.tensor(s, dtype=torch.long, device=step_lp.device).view(1, k, 1).expand(bs, k, 1)
                total_lp = step_lp.gather(2, tok_idx).squeeze(-1).sum(dim=-1)
                seq_lps[s] = total_lp.cpu().numpy()

            for w in words:
                variant_mat = np.stack([seq_lps[s] for s in word_seqs[w]], axis=-1)
                lse, probs = aggregate_variant_logprobs(variant_mat)
                per_prompt_logprobs[w].extend(float(x) for x in lse)
                per_prompt_probs[w].extend(float(x) for x in probs)

    summary: dict[str, dict[str, float]] = {}
    for w in words:
        arr_p = np.asarray(per_prompt_probs[w], dtype=np.float64)
        arr_lp = np.asarray(per_prompt_logprobs[w], dtype=np.float64)
        summary[w] = {
            "mean_prob": float(arr_p.mean()),
            "std_prob": float(arr_p.std()),
            "mean_logprob": float(arr_lp.mean()),
            "std_logprob": float(arr_lp.std()),
            "token_sequences": [list(s) for s in word_seqs[w]],
        }
    return summary, per_prompt_logprobs
