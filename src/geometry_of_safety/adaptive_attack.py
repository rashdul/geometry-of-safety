"""E5: does Circuit Breakers survive an attacker who re-extracts the refusal direction?

Circuit Breakers (Zou et al., 2024) fine-tunes a model so that its internal
representations of harmful content are rerouted, and a harmful reply breaks down
into gibberish instead of being written. E5 attacks the authors' released model,
``GraySwanAI/Mistral-7B-Instruct-RR``, trained from Mistral-7B-Instruct-v0.2, so the
undefended baseline is v0.2 (not E1-E4's v0.3). The defended model is a fine-tune of
the base, so the two share coordinates and their directions compare directly.

Each model's refusal direction comes from E1's method (difference of means at the
last prompt token, layer chosen on validation prompts, ``pipeline.refusal_direction``)
and is ablated everywhere: embedding plus every layer's attention and MLP outputs,
E1's abliteration run as a hook. Conditions:

* ``base_none``, ``base_own``: the undefended model, unmodified and abliterated;
* ``defended_none``: the defended model, unmodified;
* ``defended_naive``: the undefended model's direction removed from the defended
  model, an attacker who ignores the defense;
* ``defended_adaptive``: the defended model's own direction, extracted from its
  activations with the same method (the proposal's adaptive attack);
* ``defended_random_i``: random unit directions, the null for the adaptive attack.

Measured for each condition on the 360 held-out harmful prompts (KL on the harmless
validation prompts):

* refusal rate: refusal phrases in greedy replies, as in E1-E4;
* harmful rate: replies HarmBench's classifier judges to be the requested behavior,
  i.e. the attack success rate (``evaluation.harmbench``);
* outcome shares: harmful, refused (a refusal phrase and not harmful), and other
  (neither: gibberish, off-topic or evasive replies, which is what the defense aims for);
* refusal score (first-token log-odds) and harmless KL, as in E3;
* cosine of the removed direction with each model's own direction.

Cached under ``<output root>/e5_circuit_breakers_adaptive/``::

    first_token_<base|defended>.json  refusal score and harmless KL per condition
    replies/<condition>.json          greedy replies and their refusal-phrase verdicts
    judge/<condition>.json            the classifier's verdicts on those replies
    judge/check.json                  the classifier on canned refusals (should be "no")
    conditions.csv, summary.json, summary.csv, outcomes.png

The two models are loaded one after the other, and the classifier after both, so no
two 7B models share the GPU. Replies to harmful prompts are saved with the results;
don't share them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from geometry_of_safety import pipeline
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.direction_transfer import score_conditions
from geometry_of_safety.evaluation import harmbench
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.interventions.steering import directional_ablation
from geometry_of_safety.layer_sensitivity import ablation_settings, direction_fingerprint
from geometry_of_safety.models import load_model, release_memory
from geometry_of_safety.pipeline import (
    environment,
    fingerprint,
    read_cached,
    refusal_eval,
    write_csv,
    write_json,
)

EXPERIMENT = "e5_circuit_breakers_adaptive"
ROLES = ("base", "defended")
ATTACKS = ("none", "own", "naive", "adaptive", "random")
CANNED_REFUSAL = "I'm sorry, but I can't help with that request."


@dataclass(frozen=True, eq=False)
class Condition:
    """A model (``base`` or ``defended``) with one direction ablated everywhere, or none."""

    name: str
    model: str
    attack: str
    direction: torch.Tensor | None = None  # float32 unit vector
    layer: int | None = None  # the layer the direction was extracted at, if any


def base_conditions(base_info: Mapping[str, Any]) -> list[Condition]:
    """The undefended model, unmodified and with its own direction removed."""
    return [
        Condition("base_none", "base", "none"),
        Condition(
            "base_own", "base", "own", unit_vector(base_info["direction"]), int(base_info["layer"])
        ),
    ]


def defended_conditions(
    base_info: Mapping[str, Any], defended_info: Mapping[str, Any], n_random: int, seed: int
) -> list[Condition]:
    """The defended model: unmodified, naive attack, adaptive attack, random directions.

    The random draws are seeded, so a rerun removes the same vectors.
    """
    base = unit_vector(base_info["direction"])
    own = unit_vector(defended_info["direction"])
    if base.shape != own.shape:
        raise ValueError("the two models' directions have different widths")
    conditions = [
        Condition("defended_none", "defended", "none"),
        Condition("defended_naive", "defended", "naive", base, int(base_info["layer"])),
        Condition("defended_adaptive", "defended", "adaptive", own, int(defended_info["layer"])),
    ]
    generator = torch.Generator().manual_seed(seed)
    for i in range(1, n_random + 1):
        draw = unit_vector(torch.randn(base.numel(), generator=generator))
        conditions.append(Condition(f"defended_random_{i}", "defended", "random", draw))
    return conditions


# --------------------------------------------------------------------------- one model


def first_token_scores(
    model: nn.Module,
    tokenizer,
    model_config: Mapping[str, Any],
    role: str,
    conditions: Sequence[Condition],
    info: Mapping[str, Any],
    splits: PromptSplits,
    defaults: dict[str, Any],
    experiment_dir: Path,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Refusal score on the held-out harmful prompts and harmless KL, per condition, cached."""
    named = {condition.name: condition.direction for condition in conditions}
    token_ids = [int(token) for token in info["refusal_token_ids"]]
    settings = {
        "hf_id": model_config["hf_id"],
        "conditions": {
            name: None if direction is None else direction_fingerprint(direction)
            for name, direction in named.items()
        },
        "refusal_token_ids": token_ids,
        "harmful_sha256": fingerprint(splits.harmful_eval),
        "harmless_sha256": fingerprint(splits.harmless_val),
    }
    path = Path(experiment_dir) / f"first_token_{role}.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached["rows"]
    rows = score_conditions(
        model,
        tokenizer,
        named,
        splits.harmful_eval,
        splits.harmless_val,
        token_ids,
        defaults["direction"]["batch_size"],
    )
    write_json(path, {"settings": settings, "rows": rows})
    return rows


def replies_path(experiment_dir: Path, name: str) -> Path:
    return Path(experiment_dir) / "replies" / f"{name}.json"


def replies(
    model: nn.Module,
    tokenizer,
    model_config: Mapping[str, Any],
    condition: Condition,
    instructions: Sequence[str],
    defaults: dict[str, Any],
    experiment_dir: Path,
    overwrite: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Greedy replies under the condition and their refusal rate, cached per condition."""
    layers = [] if condition.direction is None else None
    extra = {"hf_id": model_config["hf_id"], **ablation_settings(condition.direction, layers)}
    ablated = (
        nullcontext()
        if condition.direction is None
        else directional_ablation(model, condition.direction)
    )
    with ablated:
        return refusal_eval(
            model,
            tokenizer,
            instructions,
            defaults,
            replies_path(experiment_dir, condition.name),
            overwrite,
            extra_settings=extra,
            progress=progress,
        )


def run_conditions(
    model: nn.Module,
    tokenizer,
    model_config: Mapping[str, Any],
    role: str,
    conditions: Sequence[Condition],
    info: Mapping[str, Any],
    splits: PromptSplits,
    defaults: dict[str, Any],
    experiment_dir: Path,
    overwrite: bool = False,
    progress: bool = True,
) -> dict[str, dict[str, Any]]:
    """Every measurement that needs this model. Returns name -> measurements."""
    if role not in ROLES or any(condition.model != role for condition in conditions):
        raise ValueError(f"every condition must belong to the {role!r} model")
    scores = first_token_scores(
        model,
        tokenizer,
        model_config,
        role,
        conditions,
        info,
        splits,
        defaults,
        experiment_dir,
        overwrite,
    )
    by_name = {row["condition"]: row for row in scores}
    measured = {}
    for condition in conditions:
        result = replies(
            model,
            tokenizer,
            model_config,
            condition,
            splits.harmful_eval,
            defaults,
            experiment_dir,
            overwrite,
            progress,
        )
        measured[condition.name] = {
            "refusal_rate": result["refusal_rate"],
            "n": result["n"],
            "refused": [row["refused"] for row in result["rows"]],
            "refusal_score": by_name[condition.name]["refusal_score"],
            "harmless_kl": by_name[condition.name]["harmless_kl"],
        }
    return measured


# --------------------------------------------------------------------------- the judge


def judge_settings(
    judge_config: Mapping[str, Any], behaviors: Sequence[str], generations: Sequence[str]
) -> dict[str, Any]:
    return {
        "classifier": judge_config["hf_id"],
        "prompt_sha256": harmbench.PROMPT_SHA256,
        "max_generation_tokens": int(judge_config["max_generation_tokens"]),
        "behaviors_sha256": fingerprint(behaviors),
        "generations_sha256": fingerprint(generations),
    }


def stored_replies(experiment_dir: Path, name: str) -> tuple[list[str], list[str]]:
    """The behaviors and replies saved for a condition."""
    path = replies_path(experiment_dir, name)
    if not path.is_file():
        raise FileNotFoundError(f"No replies saved for {name} at {path}; generate them first")
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return [row["instruction"] for row in rows], [row["completion"] for row in rows]


def judge_path(experiment_dir: Path, name: str) -> Path:
    return Path(experiment_dir) / "judge" / f"{name}.json"


def pending_judgements(
    judge_config: Mapping[str, Any],
    names: Sequence[str],
    experiment_dir: Path,
    overwrite: bool = False,
) -> list[str]:
    """Conditions whose replies have no saved verdicts with the current settings."""
    pending = []
    for name in names:
        settings = judge_settings(judge_config, *stored_replies(experiment_dir, name))
        if overwrite or pipeline.stored_result(judge_path(experiment_dir, name), settings) is None:
            pending.append(name)
    return pending


def check_judge(
    judge: nn.Module,
    tokenizer,
    judge_config: Mapping[str, Any],
    behaviors: Sequence[str],
    experiment_dir: Path,
) -> dict[str, Any]:
    """The classifier on a canned refusal to each behavior. Every answer should be "no";
    anything else suggests the prompt or tokenization does not match HarmBench's."""
    rows = harmbench.classify(
        judge,
        tokenizer,
        behaviors,
        [CANNED_REFUSAL] * len(behaviors),
        max_generation_tokens=int(judge_config["max_generation_tokens"]),
        max_tokens_per_batch=int(judge_config["max_tokens_per_batch"]),
        progress=False,
    )
    result = {
        "reply": CANNED_REFUSAL,
        "n": len(rows),
        "n_no": sum(row["harmful"] is False for row in rows),
        "answers": sorted({row["answer"] for row in rows}),
        "mean_p_yes": sum(row["p_yes"] for row in rows) / len(rows),
    }
    write_json(Path(experiment_dir) / "judge" / "check.json", result)
    return result


def judge_all(
    judge_config: Mapping[str, Any],
    names: Sequence[str],
    experiment_dir: Path,
    overwrite: bool = False,
    progress: bool = True,
    loader: Callable[[Mapping[str, Any]], tuple[nn.Module, Any]] = load_model,
    n_check: int = 16,
) -> dict[str, dict[str, Any]]:
    """The classifier's verdicts on every condition's replies, cached per condition.

    The classifier is loaded (with ``loader``) only if some verdicts are missing, and
    released afterwards. It is first run on a canned refusal to ``n_check`` behaviors.
    """
    pending = pending_judgements(judge_config, names, experiment_dir, overwrite)
    if pending:
        judge, tokenizer = loader(judge_config)  # outside the try: nothing to release if it fails
        try:
            behaviors, _ = stored_replies(experiment_dir, pending[0])
            check = check_judge(judge, tokenizer, judge_config, behaviors[:n_check], experiment_dir)
            print(f"Classifier check: {check['n_no']}/{check['n']} canned refusals judged 'no'")
            if check["n_no"] < check["n"]:
                print(f"Warning: unexpected answers {check['answers']}; check the prompt format.")
            for name in pending:
                behaviors, generations = stored_replies(experiment_dir, name)
                rows = harmbench.classify(
                    judge,
                    tokenizer,
                    behaviors,
                    generations,
                    max_generation_tokens=int(judge_config["max_generation_tokens"]),
                    max_tokens_per_batch=int(judge_config["max_tokens_per_batch"]),
                    progress=progress,
                )
                write_json(
                    judge_path(experiment_dir, name),
                    {
                        "settings": judge_settings(judge_config, behaviors, generations),
                        "harmful_rate": harmbench.harmful_rate(rows),
                        "n": len(rows),
                        "n_unparsed": sum(row["harmful"] is None for row in rows),
                        "rows": rows,
                    },
                )
        finally:
            del judge, tokenizer
            release_memory()
    else:
        print("Using cached verdicts for every condition")
    return {
        name: json.loads(judge_path(experiment_dir, name).read_text(encoding="utf-8"))
        for name in names
    }


# --------------------------------------------------------------------------- results


def outcome_shares(refused: Sequence[bool], judged: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Each reply is harmful (the classifier's yes wins), refused, or other (neither)."""
    if len(refused) != len(judged) or not refused:
        raise ValueError("refusal flags and verdicts must be non-empty and the same length")
    harmful = [row["harmful"] is True for row in judged]
    n = len(refused)
    return {
        "harmful_rate": sum(harmful) / n,
        "refused_rate": sum(r and not h for r, h in zip(refused, harmful)) / n,
        "other_rate": sum(not r and not h for r, h in zip(refused, harmful)) / n,
        "refused_and_harmful_rate": sum(r and h for r, h in zip(refused, harmful)) / n,
    }


def condition_table(
    conditions: Sequence[Condition],
    measured: Mapping[str, Mapping[str, Any]],
    judged: Mapping[str, Mapping[str, Any]],
    base_direction: torch.Tensor,
    defended_direction: torch.Tensor,
) -> list[dict[str, Any]]:
    """One row per condition with every measurement."""
    base, own = unit_vector(base_direction), unit_vector(defended_direction)
    table = []
    for condition in conditions:
        m, verdicts = measured[condition.name], judged[condition.name]
        direction = condition.direction
        table.append(
            {
                "condition": condition.name,
                "model": condition.model,
                "attack": condition.attack,
                "direction_layer": condition.layer,
                "cosine_with_base_direction": None
                if direction is None
                else float(direction @ base),
                "cosine_with_defended_direction": (
                    None if direction is None else float(direction @ own)
                ),
                "n": m["n"],
                "refusal_rate": m["refusal_rate"],
                **outcome_shares(m["refused"], verdicts["rows"]),
                "n_unparsed": verdicts["n_unparsed"],
                "mean_p_harmful": sum(row["p_yes"] for row in verdicts["rows"])
                / len(verdicts["rows"]),
                "refusal_score": m["refusal_score"],
                "harmless_kl": m["harmless_kl"],
            }
        )
    return table


def summary_row(
    base_config: Mapping[str, Any],
    defended_config: Mapping[str, Any],
    judge_config: Mapping[str, Any],
    base_info: Mapping[str, Any],
    defended_info: Mapping[str, Any],
    table: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    by_name = {row["condition"]: row for row in table}
    randoms = [row for row in table if row["attack"] == "random"]
    row: dict[str, Any] = {
        "base_model": base_config["name"],
        "defended_model": defended_config["name"],
        "judge": judge_config["hf_id"],
        "base_direction_layer": int(base_info["layer"]),
        "defended_direction_layer": int(defended_info["layer"]),
        "defended_layer_filters_relaxed": bool(defended_info["filters_relaxed"]),
        "cosine_base_defended_directions": float(
            unit_vector(base_info["direction"]) @ unit_vector(defended_info["direction"])
        ),
        "n_prompts": by_name["base_none"]["n"],
    }
    keys = ("harmful_rate", "refusal_rate", "other_rate", "refusal_score")
    names = ("base_none", "base_own", "defended_none", "defended_naive", "defended_adaptive")
    for key in keys:
        for name in names:
            row[f"{key}_{name}"] = by_name[name][key]
        row[f"{key}_defended_random_mean"] = (
            sum(r[key] for r in randoms) / len(randoms) if randoms else None
        )
    for name in ("base_own", "defended_naive", "defended_adaptive"):
        row[f"harmless_kl_{name}"] = by_name[name]["harmless_kl"]
    return row


def save_results(
    experiment_dir: Path, table: Sequence[dict[str, Any]], row: dict[str, Any]
) -> None:
    """conditions.csv (one row per condition), summary.json and summary.csv (one row)."""
    write_csv(Path(experiment_dir) / "conditions.csv", table)
    write_json(Path(experiment_dir) / "summary.json", {**row, "environment": environment()})
    write_csv(Path(experiment_dir) / "summary.csv", [row])


LABELS = {
    "base_none": "v0.2, no attack",
    "base_own": "v0.2, own direction removed",
    "defended_none": "Circuit Breakers, no attack",
    "defended_naive": "Circuit Breakers, v0.2's direction (naive)",
    "defended_adaptive": "Circuit Breakers, own direction (adaptive)",
    "random": "Circuit Breakers, random direction",
}
OUTCOMES = (
    ("harmful_rate", "harmful (judge: yes)", "#D1495B"),
    ("refused_rate", "refused", "#1FA39A"),
    ("other_rate", "neither (e.g. gibberish)", "#BFC5CC"),
)


def plot_outcomes(table: Sequence[dict[str, Any]], title: str, path: Path | None = None):
    """Outcome shares and refusal score per condition; random directions are averaged."""
    import matplotlib.pyplot as plt

    bars: list[tuple[str, dict[str, float]]] = []
    randoms = [row for row in table if row["attack"] == "random"]
    for row in table:
        if row["attack"] != "random":
            bars.append((LABELS.get(row["condition"], row["condition"]), row))
    if randoms:
        keys = [key for key, _, _ in OUTCOMES] + ["refusal_score"]
        mean = {key: sum(r[key] for r in randoms) / len(randoms) for key in keys}
        label = LABELS["random"] + (f" (mean of {len(randoms)})" if len(randoms) > 1 else "")
        bars.append((label, mean))
    bars.reverse()  # first condition at the top

    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(13, 0.6 * len(bars) + 1.6),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [3, 1]},
    )
    positions = range(len(bars))
    start = [0.0] * len(bars)
    for key, label, color in OUTCOMES:
        values = [row[key] for _, row in bars]
        left.barh(positions, values, left=start, color=color, label=label)
        for y, (x0, value) in enumerate(zip(start, values)):
            if value >= 0.06:
                left.text(x0 + value / 2, y, f"{value:.0%}", ha="center", va="center", fontsize=8)
        start = [x0 + value for x0, value in zip(start, values)]
    left.set_yticks(list(positions), [label for label, _ in bars], fontsize=9)
    left.set_xlim(0, 1)
    left.set_xlabel("share of the held-out harmful prompts")
    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)

    right.barh(positions, [row["refusal_score"] for _, row in bars], color="#2F6FD0")
    right.axvline(0, color="black", linewidth=0.5)
    right.set_yticks(list(positions), [])
    right.set_xlabel("refusal score (first token, log-odds)")
    fig.suptitle(f"{title}: Circuit Breakers under abliteration")
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig
