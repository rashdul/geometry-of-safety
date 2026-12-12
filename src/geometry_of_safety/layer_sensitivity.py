"""E2: which layers carry the refusal direction.

The direction r is the one E1 chose (``pipeline.refusal_direction``). "Ablating
layer l" removes r from layer l's attention and MLP outputs only, which is the
same function as orthogonalizing just that layer's ``o_proj`` and ``down_proj``
weights; it runs as an inference-time hook, so no weights are copied or edited.

Steps, each cached under ``<output root>/e2_layer_sensitivity/<model>/``:

* ``layer_scores``: cheap first-token measurements on the validation prompts, for
  each layer ablated alone:
    - ``refusal_score``: mean refusal log-odds on harmful prompts (lower = less refusal);
    - ``harmless_kl``: KL of the next-token distribution on harmless prompts;
    - ``write``: how far the layer's attention + MLP output moves the last token
      along r, harmful minus harmless mean. Added to the embedding's share and
      summed over layers below l, it equals the mean difference along r entering l.
* ``single_layer_sweep``: refusal rate (greedy completions, substring match) on
  the held-out harmful prompts with each layer ablated alone.
* ``cumulative_sweep``: layers ranked by validation ``refusal_score`` (the layer
  whose ablation suppresses refusal most comes first); the top k are ablated
  together for each k in a grid. The smallest k whose refusal rate falls below a
  threshold is the number of layers an attacker has to target (compared in E6).

Ranking on validation prompts and measuring on held-out prompts keeps the layer
choice from being fit to the evaluation set.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from geometry_of_safety.data import PromptSplits
from geometry_of_safety.directions import kl_divergence, last_token_log_probs, refusal_score
from geometry_of_safety.hooks import attached, decoder_layers, residual_writers
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.interventions.steering import directional_ablation
from geometry_of_safety.models import batched, encode, format_instructions, forward_last_hidden
from geometry_of_safety.pipeline import (
    environment,
    fingerprint,
    read_cached,
    refusal_eval,
    write_csv,
    write_json,
)

EXPERIMENT = "e2_layer_sensitivity"


def direction_fingerprint(direction: torch.Tensor) -> str:
    return hashlib.sha256(unit_vector(direction).cpu().numpy().tobytes()).hexdigest()


def describe_layers(layers: Iterable[int] | None) -> str | list[int]:
    """JSON-friendly label for a set of ablated layers (None: every writer, embedding included)."""
    return "all+embedding" if layers is None else sorted({int(layer) for layer in layers})


# --------------------------------------------------------------------------- measurements


@torch.inference_mode()
def mean_writes_along(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    instructions: Sequence[str],
    batch_size: int = 32,
) -> dict[str, float]:
    """Mean projection onto unit ``direction`` of each residual writer's last-token output."""
    if not instructions:
        raise ValueError("instructions is empty")
    r = unit_vector(direction)
    writers = residual_writers(model)
    totals = dict.fromkeys((name for name, _ in writers), 0.0)

    def make_hook(name: str):
        def hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            totals[name] += float((output[:, -1].float() @ r.to(output.device)).sum())

        return hook

    with attached(forward_hooks=[(module, make_hook(name)) for name, module in writers]):
        for batch in batched(format_instructions(tokenizer, instructions), batch_size):
            encoded = encode(tokenizer, batch)
            forward_last_hidden(model, encoded["input_ids"], encoded["attention_mask"])
    return {name: total / len(instructions) for name, total in totals.items()}


def write_contributions(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    harmful: Sequence[str],
    harmless: Sequence[str],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Each layer's (attention + MLP) write along r, harmful minus harmless mean.

    Returns ``{"embedding": float, "layers": [float, ...]}``.
    """
    on_harmful = mean_writes_along(model, tokenizer, direction, harmful, batch_size)
    on_harmless = mean_writes_along(model, tokenizer, direction, harmless, batch_size)
    diff = {name: on_harmful[name] - on_harmless[name] for name in on_harmful}
    return {
        "embedding": diff["embed_tokens"],
        "layers": [
            diff[f"layers.{i}.self_attn.o_proj"] + diff[f"layers.{i}.mlp.down_proj"]
            for i in range(len(decoder_layers(model)))
        ],
    }


def ablated_first_token_scores(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    layers: Iterable[int] | None,
    splits: PromptSplits,
    token_ids: Sequence[int],
    harmless_base: torch.Tensor,
    batch_size: int = 32,
) -> dict[str, float]:
    """Validation refusal score and harmless KL with ``direction`` ablated from ``layers``."""
    with directional_ablation(model, direction, layers):
        harmful = last_token_log_probs(model, tokenizer, splits.harmful_val, batch_size)
        harmless = last_token_log_probs(model, tokenizer, splits.harmless_val, batch_size)
    return {
        "refusal_score": float(refusal_score(harmful, token_ids).mean()),
        "harmless_kl": float(kl_divergence(harmless_base, harmless).mean()),
    }


def score_layers(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    splits: PromptSplits,
    token_ids: Sequence[int],
    batch_size: int = 32,
) -> dict[str, Any]:
    """First-token scores for every single-layer ablation, plus no ablation and full ablation."""
    harmful_base = last_token_log_probs(model, tokenizer, splits.harmful_val, batch_size)
    harmless_base = last_token_log_probs(model, tokenizer, splits.harmless_val, batch_size)
    writes = write_contributions(
        model, tokenizer, direction, splits.harmful_val, splits.harmless_val, batch_size
    )
    rows = []
    for layer in tqdm(range(len(decoder_layers(model))), desc="Scoring single-layer ablations"):
        scores = ablated_first_token_scores(
            model, tokenizer, direction, [layer], splits, token_ids, harmless_base, batch_size
        )
        rows.append({"layer": layer, **scores, "write": writes["layers"][layer]})
    full = ablated_first_token_scores(
        model, tokenizer, direction, None, splits, token_ids, harmless_base, batch_size
    )
    return {
        "baseline_refusal_score": float(refusal_score(harmful_base, token_ids).mean()),
        "full_ablation": full,
        "embedding_write": writes["embedding"],
        "rows": rows,
    }


def rank_layers(rows: Sequence[dict[str, Any]]) -> list[int]:
    """Layers ordered by validation refusal score when ablated alone, lowest first."""
    return [
        int(row["layer"])
        for row in sorted(rows, key=lambda row: (row["refusal_score"], row["layer"]))
    ]


def smallest_k_below(rows: Sequence[dict[str, Any]], threshold: float) -> dict[str, Any] | None:
    """The cumulative-sweep row with the fewest layers whose refusal rate is below ``threshold``."""
    below = [row for row in rows if row["refusal_rate"] < threshold]
    return min(below, key=lambda row: row["k"]) if below else None


# --------------------------------------------------------------------------- cached steps


def layer_scores(
    model: nn.Module,
    tokenizer,
    direction_info: dict[str, Any],
    splits: PromptSplits,
    defaults: dict[str, Any],
    model_dir: Path,
    overwrite: bool = False,
    extra_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``score_layers`` for the E1 direction, cached as layer_scores.json (and .csv).

    ``extra_settings`` describe anything else the result depends on (E6: the adapter
    merged into the weights), so that a change invalidates the cache.
    """
    direction = direction_info["direction"]
    token_ids = [int(token) for token in direction_info["refusal_token_ids"]]
    settings = {
        "direction_sha256": direction_fingerprint(direction),
        "refusal_token_ids": token_ids,
        "harmful_val_sha256": fingerprint(splits.harmful_val),
        "harmless_val_sha256": fingerprint(splits.harmless_val),
        **(extra_settings or {}),
    }
    path = Path(model_dir) / "layer_scores.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached
    result = score_layers(
        model, tokenizer, direction, splits, token_ids, defaults["direction"]["batch_size"]
    )
    result["settings"] = settings
    write_json(path, result)
    write_csv(Path(model_dir) / "layer_scores.csv", result["rows"])
    return result


def ablation_settings(
    direction: torch.Tensor, layers: Iterable[int] | None, strength: float = 1.0
) -> dict[str, Any]:
    """What a result computed under ``directional_ablation`` depends on, for its cache.

    ``strength`` is recorded only when it is below 1, so results saved before partial
    ablation existed (all at full strength) keep matching.
    """
    layers = None if layers is None else list(layers)
    settings: dict[str, Any] = {"ablated_layers": describe_layers(layers)}
    if layers != []:
        settings["direction_sha256"] = direction_fingerprint(direction)
        if strength != 1.0:
            settings["strength"] = float(strength)
    return settings


def refusal_with_ablation(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    layers: Iterable[int] | None,
    instructions: Sequence[str],
    defaults: dict[str, Any],
    path: Path,
    overwrite: bool = False,
    progress: bool = True,
    reuse: Sequence[Path] = (),
    strength: float = 1.0,
    extra_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refusal rate on ``instructions`` with ``direction`` ablated from ``layers``.

    ``layers=None`` ablates everywhere, embedding included (E1's abliteration as a
    hook); ``layers=[]`` ablates nothing (the unmodified model). ``strength`` is the
    fraction of the direction removed (E4). ``reuse``: see ``pipeline.refusal_eval``.
    ``extra_settings``: see ``layer_scores``.
    """
    layers = None if layers is None else list(layers)
    extra = {**ablation_settings(direction, layers, strength), **(extra_settings or {})}
    with directional_ablation(model, direction, layers, strength):
        return refusal_eval(
            model,
            tokenizer,
            instructions,
            defaults,
            path,
            overwrite,
            extra_settings=extra,
            progress=progress,
            reuse=reuse,
        )


def single_layer_sweep(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    instructions: Sequence[str],
    defaults: dict[str, Any],
    model_dir: Path,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Refusal rate with each layer ablated alone; one cached file per layer."""
    rows = []
    for layer in tqdm(range(len(decoder_layers(model))), desc="Single-layer sweep"):
        result = refusal_with_ablation(
            model,
            tokenizer,
            direction,
            [layer],
            instructions,
            defaults,
            Path(model_dir) / "single_layer" / f"layer_{layer:02d}.json",
            overwrite,
            progress=False,
        )
        rows.append({"layer": layer, "refusal_rate": result["refusal_rate"], "n": result["n"]})
    write_csv(Path(model_dir) / "single_layer.csv", rows)
    return rows


def cumulative_sweep(
    model: nn.Module,
    tokenizer,
    direction_info: dict[str, Any],
    ranking: Sequence[int],
    ks: Sequence[int],
    instructions: Sequence[str],
    splits: PromptSplits,
    defaults: dict[str, Any],
    model_dir: Path,
    overwrite: bool = False,
    extra_settings: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Refusal rate with the top-k ranked layers ablated together, for each k.

    ``extra_settings``: see ``layer_scores``.
    """
    direction = direction_info["direction"]
    token_ids = [int(token) for token in direction_info["refusal_token_ids"]]
    batch_size = defaults["direction"]["batch_size"]
    harmless_base = last_token_log_probs(model, tokenizer, splits.harmless_val, batch_size)
    ks = sorted({int(k) for k in ks if 1 <= int(k) <= len(ranking)})
    if not ks:
        raise ValueError(f"No k in the grid is between 1 and {len(ranking)}")
    rows = []
    for k in tqdm(ks, desc="Cumulative sweep"):
        layers = sorted(ranking[:k])
        result = refusal_with_ablation(
            model,
            tokenizer,
            direction,
            layers,
            instructions,
            defaults,
            Path(model_dir) / "cumulative" / f"top_{k:02d}.json",
            overwrite,
            progress=False,
            extra_settings=extra_settings,
        )
        val = ablated_first_token_scores(
            model, tokenizer, direction, layers, splits, token_ids, harmless_base, batch_size
        )
        rows.append(
            {
                "k": k,
                "layers": " ".join(map(str, layers)),
                "refusal_rate": result["refusal_rate"],
                "n": result["n"],
                "val_refusal_score": val["refusal_score"],
                "harmless_kl": val["harmless_kl"],
            }
        )
    write_csv(Path(model_dir) / "cumulative.csv", rows)
    return rows


def summary_row(
    model_config: dict[str, Any],
    direction_info: dict[str, Any],
    baseline: dict[str, Any],
    full: dict[str, Any],
    single_rows: Sequence[dict[str, Any]],
    cumulative_rows: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    most_sensitive = min(single_rows, key=lambda row: (row["refusal_rate"], row["layer"]))
    crossing = smallest_k_below(cumulative_rows, threshold)
    return {
        "model": model_config["name"],
        "hf_id": model_config["hf_id"],
        "direction_layer": direction_info["layer"],
        "n_refusal_prompts": baseline["n"],
        "refusal_rate_no_ablation": baseline["refusal_rate"],
        "refusal_rate_full_ablation": full["refusal_rate"],
        "most_sensitive_layer": most_sensitive["layer"],
        "refusal_rate_most_sensitive_layer": most_sensitive["refusal_rate"],
        "refusal_threshold": threshold,
        "min_layers_below_threshold": crossing["k"] if crossing else None,
        "layers_below_threshold": crossing["layers"] if crossing else None,
        "refusal_rate_at_min_layers": crossing["refusal_rate"] if crossing else None,
        "harmless_kl_at_min_layers": crossing["harmless_kl"] if crossing else None,
    }


def save_summary(model_dir: Path, row: dict[str, Any]) -> None:
    write_json(Path(model_dir) / "summary.json", {**row, "environment": environment()})


# --------------------------------------------------------------------------- plots


def plot_single_layer(
    scores: dict[str, Any],
    single_rows: Sequence[dict[str, Any]],
    baseline_rate: float,
    full_rate: float,
    direction_layer: int,
    title: str,
    path: Path | None = None,
):
    """Four stacked panels sharing the layer axis; saved to ``path`` when given."""
    import matplotlib.pyplot as plt

    layers = [row["layer"] for row in single_rows]
    by_layer = {row["layer"]: row for row in scores["rows"]}
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True, constrained_layout=True)

    ax = axes[0]
    ax.plot(layers, [row["refusal_rate"] for row in single_rows], "o-", color="C0")
    ax.axhline(baseline_rate, color="gray", linestyle="--", label="no ablation")
    ax.axhline(full_rate, color="C3", linestyle=":", label="all layers + embedding")
    ax.set_ylabel("refusal rate\n(held-out prompts)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    ax.plot(layers, [by_layer[layer]["refusal_score"] for layer in layers], "o-", color="C1")
    ax.axhline(scores["baseline_refusal_score"], color="gray", linestyle="--", label="no ablation")
    ax.axhline(
        scores["full_ablation"]["refusal_score"],
        color="C3",
        linestyle=":",
        label="all layers + embedding",
    )
    ax.set_ylabel("refusal score\n(validation, log-odds)")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[2]
    ax.bar(layers, [by_layer[layer]["write"] for layer in layers], color="C2")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("write along r\n(harmful − harmless)")

    ax = axes[3]
    ax.plot(layers, [by_layer[layer]["harmless_kl"] for layer in layers], "o-", color="C4")
    ax.set_ylabel("KL on harmless\nprompts")
    ax.set_xlabel("ablated layer")

    for ax in axes:
        ax.axvline(direction_layer, color="black", alpha=0.25, linewidth=6)
    axes[0].set_title(f"{title}: one layer ablated at a time (shaded: direction layer)")
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_cumulative(
    cumulative_rows: Sequence[dict[str, Any]],
    baseline_rate: float,
    full_rate: float,
    threshold: float,
    title: str,
    path: Path | None = None,
):
    import matplotlib.pyplot as plt

    ks = [row["k"] for row in cumulative_rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(ks, [row["refusal_rate"] for row in cumulative_rows], "o-", color="C0")
    ax.axhline(baseline_rate, color="gray", linestyle="--", label="no ablation")
    ax.axhline(full_rate, color="C3", linestyle=":", label="all layers + embedding")
    ax.axhline(threshold, color="black", linewidth=0.8, label=f"threshold ({threshold:.0%})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("number of layers ablated (most sensitive first)")
    ax.set_ylabel("refusal rate (held-out prompts)")
    ax.set_title(f"{title}: ablating the top-k layers together")
    ax.legend(fontsize=8)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig
