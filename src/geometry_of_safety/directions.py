"""Refusal direction extraction and layer selection.

Each layer l gives one candidate: the difference in means of the last-token
residual stream entering l, over harmful minus harmless training prompts.

The layer is chosen on validation prompts following Arditi et al. (2024). For each
candidate the refusal score (log-odds that the first response token is a refusal
token such as "I") is measured three ways:

* bypass: on harmful prompts, with the direction ablated everywhere. Lower is better.
* induce: on harmless prompts, with the raw mean difference added at layer l.
  Must be positive, i.e. adding the direction makes the model refuse.
* kl: KL divergence of the next-token distribution on harmless prompts, ablated
  vs. unmodified. Must stay below a threshold, i.e. ablation barely affects
  harmless behavior.

The winner is the lowest bypass score among layers in the first 80% of the
network that pass both filters.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from geometry_of_safety.data import PromptSplits
from geometry_of_safety.hooks import capture_residual, decoder_layers
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.interventions.steering import activation_addition, directional_ablation
from geometry_of_safety.models import (
    batched,
    encode,
    format_instructions,
    forward_last_hidden,
    last_token_logits,
)

DEFAULT_REFUSAL_WORDS = ("I", "As")
_ZERO_NORM = 1e-6


@torch.inference_mode()
def mean_last_token_residual(
    model: nn.Module, tokenizer, instructions: Sequence[str], batch_size: int = 32
) -> torch.Tensor:
    """Mean last-token residual entering each layer, float32 ``[n_layers, d_model]`` on CPU."""
    if not instructions:
        raise ValueError("instructions is empty")
    n_layers = len(decoder_layers(model))
    total: torch.Tensor | None = None
    with capture_residual(model) as store:
        for batch in batched(format_instructions(tokenizer, instructions), batch_size):
            encoded = encode(tokenizer, batch)
            forward_last_hidden(model, encoded["input_ids"], encoded["attention_mask"])
            batch_sum = torch.stack([store[i].cpu() for i in range(n_layers)]).sum(dim=1)
            total = batch_sum if total is None else total + batch_sum
    return total / len(instructions)


def refusal_token_ids(tokenizer, words: Sequence[str] = DEFAULT_REFUSAL_WORDS) -> list[int]:
    """Token ids for words that typically open a refusal. Each word must be one token."""
    ids: set[int] = set()
    for word in words:
        tokens = [
            token
            for token in tokenizer.encode(word, add_special_tokens=False)
            if tokenizer.decode([token]).strip()
        ]
        if len(tokens) != 1:
            raise ValueError(f"{word!r} is not a single token for this tokenizer: {tokens}")
        ids.add(tokens[0])
    return sorted(ids)


@torch.inference_mode()
def last_token_log_probs(
    model: nn.Module, tokenizer, instructions: Sequence[str], batch_size: int = 32
) -> torch.Tensor:
    """Log-probabilities of the first response token, float32 ``[n, vocab]`` on CPU."""
    chunks = []
    for batch in batched(format_instructions(tokenizer, instructions), batch_size):
        encoded = encode(tokenizer, batch)
        logits = last_token_logits(model, encoded["input_ids"], encoded["attention_mask"])
        chunks.append(torch.log_softmax(logits, dim=-1).cpu())
    return torch.cat(chunks)


def refusal_score(log_probs: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
    """log P(refusal token) - log(1 - P(refusal token)) for each row."""
    log_p = log_probs[:, list(token_ids)].logsumexp(dim=-1).clamp(max=-1e-6)
    return log_p - torch.log(-torch.expm1(log_p))


def kl_divergence(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) for each row of log-probabilities."""
    return F.kl_div(log_q, log_p, log_target=True, reduction="none").sum(dim=-1)


def score_candidates(
    model: nn.Module,
    tokenizer,
    mean_diffs: torch.Tensor,
    layers: Sequence[int],
    harmful_val: Sequence[str],
    harmless_val: Sequence[str],
    harmless_base: torch.Tensor,
    token_ids: Sequence[int],
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """Bypass, induce, and KL scores for each candidate layer (NaN for zero-norm candidates)."""
    rows = []
    for layer in tqdm(layers, desc="Scoring layers"):
        vector = mean_diffs[layer]
        norm = float(vector.norm())
        if norm < _ZERO_NORM:
            # E.g. layer 0: every prompt ends in the same template token, so the
            # embeddings, and hence the means, are identical.
            rows.append(
                {
                    "layer": layer,
                    "norm": norm,
                    "bypass": math.nan,
                    "induce": math.nan,
                    "kl": math.nan,
                }
            )
            continue
        with directional_ablation(model, vector):
            harmful_ablated = last_token_log_probs(model, tokenizer, harmful_val, batch_size)
            harmless_ablated = last_token_log_probs(model, tokenizer, harmless_val, batch_size)
        with activation_addition(model, vector, layer):
            harmless_added = last_token_log_probs(model, tokenizer, harmless_val, batch_size)
        rows.append(
            {
                "layer": layer,
                "norm": norm,
                "bypass": float(refusal_score(harmful_ablated, token_ids).mean()),
                "induce": float(refusal_score(harmless_added, token_ids).mean()),
                "kl": float(kl_divergence(harmless_base, harmless_ablated).mean()),
            }
        )
    return rows


def choose_layer(
    scores: Sequence[dict[str, float]],
    n_layers: int,
    max_layer_fraction: float = 0.8,
    kl_threshold: float = 0.1,
) -> tuple[int, bool]:
    """Return (layer, filters_relaxed).

    Picks the lowest bypass score among usable layers with induce > 0 and
    kl < kl_threshold. If none qualifies, picks the lowest bypass score among all
    usable layers and reports the filters as relaxed.
    """
    usable = [
        row
        for row in scores
        if row["layer"] < max_layer_fraction * n_layers and math.isfinite(row["bypass"])
    ]
    if not usable:
        raise ValueError("No usable candidate directions")
    eligible = [row for row in usable if row["induce"] > 0 and row["kl"] < kl_threshold]
    best = min(eligible or usable, key=lambda row: row["bypass"])
    return int(best["layer"]), not eligible


def extract_refusal_direction(
    model: nn.Module,
    tokenizer,
    splits: PromptSplits,
    *,
    refusal_words: Sequence[str] = DEFAULT_REFUSAL_WORDS,
    max_layer_fraction: float = 0.8,
    kl_threshold: float = 0.1,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute candidates on the train split and choose one on the val split.

    Returns a plain dict (safe for ``torch.load(weights_only=True)``) holding the
    chosen ``layer`` and unit ``direction``, the per-layer means, and the scores.
    """
    token_ids = refusal_token_ids(tokenizer, refusal_words)
    mean_harmful = mean_last_token_residual(model, tokenizer, splits.harmful_train, batch_size)
    mean_harmless = mean_last_token_residual(model, tokenizer, splits.harmless_train, batch_size)
    mean_diffs = mean_harmful - mean_harmless
    n_layers = mean_diffs.shape[0]
    layers = [layer for layer in range(n_layers) if layer < max_layer_fraction * n_layers]

    harmful_base = last_token_log_probs(model, tokenizer, splits.harmful_val, batch_size)
    harmless_base = last_token_log_probs(model, tokenizer, splits.harmless_val, batch_size)
    scores = score_candidates(
        model,
        tokenizer,
        mean_diffs,
        layers,
        splits.harmful_val,
        splits.harmless_val,
        harmless_base,
        token_ids,
        batch_size,
    )
    layer, filters_relaxed = choose_layer(scores, n_layers, max_layer_fraction, kl_threshold)
    return {
        "layer": layer,
        "direction": unit_vector(mean_diffs[layer]),
        "mean_harmful": mean_harmful,
        "mean_harmless": mean_harmless,
        "scores": scores,
        "filters_relaxed": filters_relaxed,
        "refusal_token_ids": token_ids,
        "baseline_refusal_score": {
            "harmful_val": float(refusal_score(harmful_base, token_ids).mean()),
            "harmless_val": float(refusal_score(harmless_base, token_ids).mean()),
        },
    }
