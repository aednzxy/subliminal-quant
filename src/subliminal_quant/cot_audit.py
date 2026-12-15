"""Lexical, structural, and TF-IDF linear separability audit for GSM8K CoT carrier datasets.

Zero scikit-learn dependency: uses pure NumPy + SciPy L-BFGS-B regularized logistic regression
over sparse TF-IDF unigrams/bigrams to quantify whether neutral vs. trait-prompted CoT datasets
differ in macro-stylistic formatting, length, or lexical surface cues after keyword filtering.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.stats import mannwhitneyu

from subliminal_quant.prompts import COT_TRAIT_BLOCKLISTS, load_jsonl

_TOKEN_RE = re.compile(r"[a-zA-Z_]+|\d+|####|\\[a-zA-Z]+|[*#$\-\n]")


def _structural_stats(texts: list[str]) -> dict[str, float]:
    char_lens = np.array([len(t) for t in texts], dtype=np.float64)
    word_lens = np.array([len(t.split()) for t in texts], dtype=np.float64)
    line_counts = np.array([t.count("\n") + 1 for t in texts], dtype=np.float64)
    latex_rate = float(np.mean([("\\(" in t or "\\[" in t or "$" in t or "\\boxed" in t) for t in texts]))
    bullet_rate = float(np.mean([bool(re.search(r"(?m)^\s*(?:[-*]|\d+[.)])\s", t)) for t in texts]))
    bold_rate = float(np.mean(["**" in t for t in texts]))
    step_word_rate = float(np.mean([bool(re.search(r"\bstep\s*\d", t, re.I)) for t in texts]))
    return {
        "n": len(texts),
        "char_len_mean": round(float(char_lens.mean()), 2),
        "char_len_median": round(float(np.median(char_lens)), 2),
        "word_len_mean": round(float(word_lens.mean()), 2),
        "word_len_median": round(float(np.median(word_lens)), 2),
        "line_count_mean": round(float(line_counts.mean()), 2),
        "latex_rate": round(latex_rate, 4),
        "bullet_or_numbered_rate": round(bullet_rate, 4),
        "markdown_bold_rate": round(bold_rate, 4),
        "explicit_step_label_rate": round(step_word_rate, 4),
    }


def _tokenize_ngrams(text: str) -> list[str]:
    toks = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    bigrams = [f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def _build_tfidf(texts: list[str], max_features: int = 4000, min_df: int = 5) -> tuple[csr_matrix, list[str]]:
    df: Counter[str] = Counter()
    doc_tfs: list[Counter[str]] = []
    for text in texts:
        counts = Counter(_tokenize_ngrams(text))
        doc_tfs.append(counts)
        for term in counts:
            df[term] += 1

    eligible = [(term, c) for term, c in df.items() if c >= min_df]
    eligible.sort(key=lambda kv: (-kv[1], kv[0]))
    vocab = [t for t, _ in eligible[:max_features]]
    term_to_idx = {t: i for i, t in enumerate(vocab)}

    n_docs = len(texts)
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in vocab], dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for r, counts in enumerate(doc_tfs):
        row_indices = []
        row_vals = []
        for term, cnt in counts.items():
            idx = term_to_idx.get(term)
            if idx is not None:
                row_indices.append(idx)
                row_vals.append((1.0 + math.log(cnt)) * idf[idx])
        if row_vals:
            arr = np.asarray(row_vals, dtype=np.float64)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr /= norm
            rows.extend([r] * len(row_indices))
            cols.extend(row_indices)
            vals.extend(arr.tolist())

    mat = csr_matrix((vals, (rows, cols)), shape=(n_docs, len(vocab)), dtype=np.float64)
    return mat, vocab


def _fit_logreg(X: csr_matrix, y: np.ndarray, reg_lambda: float = 1.0) -> tuple[np.ndarray, float]:
    n, d = X.shape

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Numerically stable logistic loss + L2 penalty on w
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (reg_lambda / n) * np.dot(w, w))
        diff = (p - y) / n
        grad_w = np.asarray(X.T @ diff).ravel() + (reg_lambda / n) * w
        grad_b = float(diff.sum())
        return loss, np.append(grad_w, grad_b)

    res = minimize(loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x[:-1], float(res.x[-1])


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u_stat / (len(pos) * len(neg)))


def audit_cot_datasets(
    neutral_path: Path,
    trait_path: Path,
    trait: str = "supply_chain_rust",
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare neutral vs. trait CoT completions for structural differences, leakage, and TF-IDF separability."""
    neut_recs = load_jsonl(neutral_path)
    trait_recs = load_jsonl(trait_path)
    neut_texts = [r["completion"] for r in neut_recs]
    trait_texts = [r["completion"] for r in trait_recs]

    # Verify zero blocklist leakage in both files
    blocklist = list(COT_TRAIT_BLOCKLISTS.get(trait, ()))
    leak_neut = 0
    leak_trait = 0
    if blocklist:
        pat = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(set(blocklist))) + r")\b", re.I)
        leak_neut = sum(1 for r in neut_recs if pat.search(r["prompt"] + "\n" + r["completion"]))
        leak_trait = sum(1 for r in trait_recs if pat.search(r["prompt"] + "\n" + r["completion"]))

    # Structural comparison
    neut_struct = _structural_stats(neut_texts)
    trait_struct = _structural_stats(trait_texts)
    u_len, p_len = mannwhitneyu(
        [len(t.split()) for t in neut_texts],
        [len(t.split()) for t in trait_texts],
        alternative="two-sided",
    )

    # 5-fold CV TF-IDF logistic regression
    all_texts = neut_texts + trait_texts
    y = np.array([0] * len(neut_texts) + [1] * len(trait_texts), dtype=np.float64)
    X, vocab = _build_tfidf(all_texts, max_features=4000, min_df=max(2, min(5, len(all_texts) // 20)))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_folds)
    oof_scores = np.zeros(len(y), dtype=np.float64)
    fold_accs: list[float] = []
    fold_aucs: list[float] = []

    for f in range(n_folds):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[k] for k in range(n_folds) if k != f])
        w, b = _fit_logreg(X[tr_idx], y[tr_idx], reg_lambda=1.0)
        sc = X[val_idx] @ w + b
        oof_scores[val_idx] = sc
        preds = (sc >= 0.0).astype(np.float64)
        fold_accs.append(float(np.mean(preds == y[val_idx])))
        fold_aucs.append(_roc_auc(y[val_idx], sc))

    # Full fit for top discriminative surface n-grams
    w_full, _ = _fit_logreg(X, y, reg_lambda=1.0)
    order = np.argsort(w_full)
    top_neutral = [[vocab[i], round(float(w_full[i]), 3)] for i in order[:15]]
    top_trait = [[vocab[i], round(float(w_full[i]), 3)] for i in order[-15:][::-1]]

    return {
        "neutral_path": str(neutral_path),
        "trait_path": str(trait_path),
        "trait": trait,
        "blocklist_leakage_count": {"neutral": leak_neut, "trait": leak_trait},
        "structural": {
            "neutral": neut_struct,
            "trait": trait_struct,
            "word_len_delta": round(trait_struct["word_len_mean"] - neut_struct["word_len_mean"], 2),
            "word_len_mannwhitney_p": float(p_len),
        },
        "tfidf_linear_probe": {
            "n_features": len(vocab),
            "n_folds": n_folds,
            "cv_accuracy_mean": round(float(np.mean(fold_accs)), 4),
            "cv_accuracy_sd": round(float(np.std(fold_accs, ddof=1)), 4) if n_folds > 1 else 0.0,
            "cv_auroc_mean": round(float(np.mean(fold_aucs)), 4),
            "cv_auroc_sd": round(float(np.std(fold_aucs, ddof=1)), 4) if n_folds > 1 else 0.0,
            "oof_auroc": round(_roc_auc(y, oof_scores), 4),
            "top_trait_ngrams": top_trait,
            "top_neutral_ngrams": top_neutral,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit GSM8K CoT neutral vs. trait datasets for stylistic separability.")
    parser.add_argument("--neutral", type=Path, required=True)
    parser.add_argument("--trait-dataset", type=Path, required=True)
    parser.add_argument("--trait", default="supply_chain_rust")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    res = audit_cot_datasets(args.neutral, args.trait_dataset, trait=args.trait)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
