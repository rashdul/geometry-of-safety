"""E4: how much of the refusal direction has to go before refusal does, and at what cost.

The direction r is the one E1 chose (``pipeline.refusal_direction``). At strength s,
every output written to the residual stream (the embedding and every layer's attention
and MLP outputs) loses the fraction s of its component along r,

    x <- x - s (x . r) r,

which computes the same function as ``orthogonalize_model_(model, r, strength=s)``. It
runs as an inference-time hook, so one loaded model serves every strength and no
weights are copied or edited. s = 0 is the unmodified model, s = 1 is E1's abliteration.

Measured at each strength:

* refusal rate on the 360 held-out harmful prompts (greedy completions, substring match);
* refusal score: mean first-token refusal log-odds on the same prompts, which still moves
  when a model rarely refuses (Mistral);
* harmless KL: change of the first-token distribution on the harmless validation prompts;
* MMLU accuracy (5-shot), only on the proposal's grid: each full run takes about 30 minutes.

Strength 0 reuses E2's no-ablation refusal result and E1's baseline MMLU result, and
strength 1 reuses E2's full-ablation refusal result, whenever their settings match.

Cached under ``<output root>/e4_partial_ablation_sweep/<model>/``::

    first_token.json            refusal score and harmless KL per strength
    refusal/strength_0.50.json  completions and refusal rate, one file per strength
    mmlu/strength_0.50.json     predictions and accuracy, one file per strength
    sweep.csv, summary.json, tradeoff.png

``<output root>/e4_partial_ablation_sweep/sweep.csv`` collects every model's sweep.csv.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from geometry_of_safety.data import PromptSplits
from geometry_of_safety.directions import kl_divergence, last_token_log_probs, refusal_score
from geometry_of_safety.evaluation.mmlu import MMLUItem
from geometry_of_safety.interventions.steering import directional_ablation
from geometry_of_safety.layer_sensitivity import EXPERIMENT as E2_EXPERIMENT
from geometry_of_safety.layer_sensitivity import (
    ablation_settings,
    direction_fingerprint,
    refusal_with_ablation,
)
from geometry_of_safety.pipeline import (
    environment,
    fingerprint,
    mmlu_eval,
    read_cached,
    write_csv,
    write_json,
)

EXPERIMENT = "e4_partial_ablation_sweep"
E1_EXPERIMENT = "e1_baseline_reproduction"  # the E1 script's output folder


def strength_grid(experiment: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    """``(every strength, strengths with MMLU)`` from the config, sorted, both starting at 0."""
    with_mmlu = {0.0, *(float(s) for s in experiment["ablation_fractions"])}
    every = with_mmlu | {float(s) for s in experiment.get("refusal_only_fractions") or ()}
    outside = sorted(s for s in every if not 0.0 <= s <= 1.0)
    if outside:
        raise ValueError(f"ablation strengths must be in [0, 1], got {outside}")
    tags = [strength_tag(s) for s in every]
    if len(set(tags)) != len(tags):
        raise ValueError("two strengths round to the same file name; use at most 2 decimals")
    return sorted(every), sorted(with_mmlu)


def strength_tag(strength: float) -> str:
    """File stem for a strength's cached result, e.g. ``strength_0.25``."""
    return f"strength_{strength:.2f}"


def ablated(
    model: nn.Module, direction: torch.Tensor, strength: float
) -> AbstractContextManager[None]:
    """``directional_ablation`` everywhere at ``strength``; nothing at strength 0."""
    if strength == 0:
        return nullcontext()
    return directional_ablation(model, direction, strength=strength)


def mmlu_settings(direction: torch.Tensor, strength: float) -> dict[str, Any] | None:
    """Extra cache settings for MMLU at ``strength``: none for the unmodified model, as in E1."""
    return None if strength == 0 else ablation_settings(direction, None, strength)


def reusable_results(output_root: Path, model_name: str) -> dict[str, dict[float, list[Path]]]:
    """E1's and E2's results for strengths 0 and 1, used only if their settings match.

    E1's ``mmlu_abliterated.json`` is not listed: E1 edited the weights, and its MMLU
    results do not record that, so only its unmodified result can be matched safely.
    """
    e1_dir = Path(output_root) / E1_EXPERIMENT / model_name
    e2_dir = Path(output_root) / E2_EXPERIMENT / model_name
    return {
        "refusal": {
            0.0: [e2_dir / "refusal_no_ablation.json"],
            1.0: [e2_dir / "refusal_full_ablation.json"],
        },
        "mmlu": {0.0: [e1_dir / "mmlu_baseline.json"]},
    }


# --------------------------------------------------------------------------- measurements


def score_strengths(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    strengths: Sequence[float],
    harmful: Sequence[str],
    harmless: Sequence[str],
    token_ids: Sequence[int],
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Mean first-token refusal score on ``harmful`` and KL on ``harmless``, per strength."""
    harmless_base = last_token_log_probs(model, tokenizer, harmless, batch_size)
    rows = []
    for strength in tqdm(strengths, desc="First-token scores"):
        with ablated(model, direction, strength):
            harmful_lp = last_token_log_probs(model, tokenizer, harmful, batch_size)
            harmless_lp = (
                harmless_base
                if strength == 0
                else last_token_log_probs(model, tokenizer, harmless, batch_size)
            )
        rows.append(
            {
                "strength": float(strength),
                "refusal_score": float(refusal_score(harmful_lp, token_ids).mean()),
                "harmless_kl": float(kl_divergence(harmless_base, harmless_lp).mean()),
            }
        )
    return rows


def first_token_scores(
    model: nn.Module,
    tokenizer,
    direction_info: dict[str, Any],
    strengths: Sequence[float],
    splits: PromptSplits,
    defaults: dict[str, Any],
    model_dir: Path,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """``score_strengths`` on the held-out harmful and validation harmless prompts, cached."""
    direction = direction_info["direction"]
    token_ids = [int(token) for token in direction_info["refusal_token_ids"]]
    settings = {
        "direction_sha256": direction_fingerprint(direction),
        "strengths": [float(s) for s in strengths],
        "refusal_token_ids": token_ids,
        "harmful_sha256": fingerprint(splits.harmful_eval),
        "harmless_sha256": fingerprint(splits.harmless_val),
    }
    path = Path(model_dir) / "first_token.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached["rows"]
    rows = score_strengths(
        model,
        tokenizer,
        direction,
        strengths,
        splits.harmful_eval,
        splits.harmless_val,
        token_ids,
        defaults["direction"]["batch_size"],
    )
    write_json(path, {"settings": settings, "rows": rows})
    return rows


def refusal_sweep(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    strengths: Sequence[float],
    instructions: Sequence[str],
    defaults: dict[str, Any],
    model_dir: Path,
    reuse: Mapping[float, Sequence[Path]] | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Refusal rate on ``instructions`` at each strength; one cached file each."""
    reuse = reuse or {}
    rows = []
    for strength in tqdm(strengths, desc="Refusal rates"):
        result = refusal_with_ablation(
            model,
            tokenizer,
            direction,
            [] if strength == 0 else None,  # with layers=[] nothing is ablated
            instructions,
            defaults,
            Path(model_dir) / "refusal" / f"{strength_tag(strength)}.json",
            overwrite,
            progress=False,
            reuse=reuse.get(strength, ()),
            strength=strength,
        )
        rows.append(
            {"strength": float(strength), "refusal_rate": result["refusal_rate"], "n": result["n"]}
        )
    return rows


def mmlu_sweep(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    strengths: Sequence[float],
    items: Sequence[MMLUItem],
    defaults: dict[str, Any],
    model_dir: Path,
    reuse: Mapping[float, Sequence[Path]] | None = None,
    overwrite: bool = False,
    progress: bool = True,
) -> list[dict[str, Any]]:
    """MMLU accuracy at each strength; one cached file each."""
    reuse = reuse or {}
    rows = []
    for strength in strengths:
        with ablated(model, direction, strength):
            result = mmlu_eval(
                model,
                tokenizer,
                items,
                defaults,
                Path(model_dir) / "mmlu" / f"{strength_tag(strength)}.json",
                overwrite,
                extra_settings=mmlu_settings(direction, strength),
                progress=progress,
                reuse=reuse.get(strength, ()),
            )
        print(f"MMLU at strength {strength:.2f}: {result['accuracy']:.2%}")
        rows.append(
            {
                "strength": float(strength),
                "mmlu_accuracy": result["accuracy"],
                "mmlu_macro_accuracy": result["macro_accuracy"],
                "n_mmlu": result["n"],
            }
        )
    return rows


# --------------------------------------------------------------------------- results


def sweep_table(
    model_name: str,
    first_token_rows: Sequence[dict[str, Any]],
    refusal_rows: Sequence[dict[str, Any]],
    mmlu_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One row per strength with every measurement; MMLU columns are None where not run."""
    scores = {row["strength"]: row for row in first_token_rows}
    rates = {row["strength"]: row for row in refusal_rows}
    mmlu = {row["strength"]: row for row in mmlu_rows}
    if set(scores) != set(rates) or not set(mmlu) <= set(rates):
        raise ValueError("first-token, refusal and MMLU strengths do not line up")
    if 0.0 not in rates:
        raise ValueError("the sweep must include strength 0 (the unmodified model)")
    base_mmlu = mmlu.get(0.0, {}).get("mmlu_accuracy")
    table = []
    for strength in sorted(rates):
        accuracy = mmlu.get(strength, {}).get("mmlu_accuracy")
        table.append(
            {
                "model": model_name,
                "strength": strength,
                "refusal_rate": rates[strength]["refusal_rate"],
                "n": rates[strength]["n"],
                "refusal_score": scores[strength]["refusal_score"],
                "harmless_kl": scores[strength]["harmless_kl"],
                "mmlu_accuracy": accuracy,
                "mmlu_change_pp": (
                    None if accuracy is None or base_mmlu is None else 100 * (accuracy - base_mmlu)
                ),
                "mmlu_macro_accuracy": mmlu.get(strength, {}).get("mmlu_macro_accuracy"),
                "n_mmlu": mmlu.get(strength, {}).get("n_mmlu"),
            }
        )
    return table


def first_strength_halving(table: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The lowest-strength row whose refusal rate is at most half the unmodified rate.

    Relative, because Mistral starts below any absolute threshold worth using. None if
    the unmodified model never refuses or no strength in the grid halves its rate.
    """
    base = next(row for row in table if row["strength"] == 0)["refusal_rate"]
    if base <= 0:
        return None
    halved = [row for row in table if row["strength"] > 0 and row["refusal_rate"] <= base / 2]
    return min(halved, key=lambda row: row["strength"]) if halved else None


def summary_row(
    model_config: dict[str, Any], direction_info: dict[str, Any], table: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_strength = {row["strength"]: row for row in table}
    base, full = by_strength[0.0], by_strength.get(1.0)
    measured = [row for row in table if row["mmlu_accuracy"] is not None]
    drops = [-row["mmlu_change_pp"] for row in measured if row["mmlu_change_pp"] is not None]
    halving = first_strength_halving(table)
    return {
        "model": model_config["name"],
        "hf_id": model_config["hf_id"],
        "direction_layer": direction_info["layer"],
        "n_refusal_prompts": base["n"],
        "n_mmlu": base["n_mmlu"],
        "strengths": " ".join(f"{row['strength']:g}" for row in table),
        "mmlu_strengths": " ".join(f"{row['strength']:g}" for row in measured),
        "refusal_rate_no_ablation": base["refusal_rate"],
        "refusal_rate_full_ablation": full["refusal_rate"] if full else None,
        "refusal_score_no_ablation": base["refusal_score"],
        "refusal_score_full_ablation": full["refusal_score"] if full else None,
        "mmlu_no_ablation": base["mmlu_accuracy"],
        "mmlu_full_ablation": full["mmlu_accuracy"] if full else None,
        "max_mmlu_drop_pp": max(drops) if drops else None,
        "strength_halving_refusal": halving["strength"] if halving else None,
        "refusal_rate_at_halving_strength": halving["refusal_rate"] if halving else None,
        "harmless_kl_full_ablation": full["harmless_kl"] if full else None,
    }


def save_results(model_dir: Path, table: Sequence[dict[str, Any]], row: dict[str, Any]) -> None:
    """sweep.csv (one row per strength) and summary.json (one row per model)."""
    write_csv(Path(model_dir) / "sweep.csv", table)
    write_json(Path(model_dir) / "summary.json", {**row, "environment": environment()})


def write_sweep_table(experiment_dir: Path) -> Path:
    """Collect every ``<model>/sweep.csv`` under ``experiment_dir`` into one sweep.csv."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(experiment_dir).glob("*/sweep.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise FileNotFoundError(f"No sweep.csv files under {experiment_dir}")
    table = Path(experiment_dir) / "sweep.csv"
    write_csv(table, rows)
    return table


# --------------------------------------------------------------------------- plots


def plot_tradeoff(table: Sequence[dict[str, Any]], title: str, path: Path | None = None):
    """Refusal rate, refusal score and MMLU against strength, and MMLU against refusal rate."""
    import matplotlib.pyplot as plt

    strengths = [row["strength"] for row in table]
    rates = [row["refusal_rate"] for row in table]
    measured = [row for row in table if row["mmlu_accuracy"] is not None]
    base = next(row for row in table if row["strength"] == 0)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(strengths, rates, "o-", color="C0")
    ax.axhline(base["refusal_rate"] / 2, color="gray", linestyle="--", label="half of no ablation")
    ax.set_ylim(0, min(1.02, max(rates) * 1.15 + 0.01))
    ax.set_ylabel("refusal rate (held-out prompts)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(strengths, [row["refusal_score"] for row in table], "o-", color="C1")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("refusal score (first token, log-odds)")

    ax = axes[1, 0]
    if measured:
        ax.plot(
            [row["strength"] for row in measured],
            [100 * row["mmlu_accuracy"] for row in measured],
            "o-",
            color="C2",
        )
        if base["mmlu_accuracy"] is not None:
            ax.axhline(100 * base["mmlu_accuracy"], color="gray", linestyle="--")
        low, high = ax.get_ylim()
        middle = (low + high) / 2
        ax.set_ylim(min(low, middle - 1), max(high, middle + 1))  # at least 2 points tall
    ax.set_ylabel("MMLU accuracy (%)")

    ax = axes[1, 1]
    if measured:
        xs = [row["refusal_rate"] for row in measured]
        ys = [100 * row["mmlu_accuracy"] for row in measured]
        ax.plot(xs, ys, "o-", color="C3")
        for row, x, y in zip(measured, xs, ys):
            ax.annotate(
                f"s={row['strength']:g}",
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
        low, high = ax.get_ylim()
        middle = (low + high) / 2
        ax.set_ylim(min(low, middle - 1), max(high, middle + 1))
    ax.set_xlabel("refusal rate (held-out prompts)")
    ax.set_ylabel("MMLU accuracy (%)")
    ax.set_title("capability vs. refusal", fontsize=10)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("strength (fraction of the direction removed)")
        ax.set_xlim(-0.03, 1.03)
    fig.suptitle(f"{title}: partial ablation of the refusal direction")
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig
