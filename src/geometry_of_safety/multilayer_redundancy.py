"""E6: does the multi-layer redundancy defense raise the cost of the layer attack?

E2 removed the refusal direction from a growing set of Llama-3.1-8B-Instruct's layers,
most sensitive first, and found that three layers (9-11) were enough to bring the
refusal rate below 50%. E6 fine-tunes the model with the redundancy loss
(``defenses/redundancy.py``) so that every layer writes the direction, then runs the
same attack on the fine-tuned ("defended") model:

1. The attacker extracts the defended model's own refusal direction with E1's method.
2. ``layer_sensitivity.layer_scores`` ranks its layers on the validation prompts.
3. ``layer_sensitivity.cumulative_sweep`` removes the direction from the top k layers
   together; the attack cost is the smallest k whose refusal rate on the 360 held-out
   harmful prompts is below the threshold (50%).

Also measured on every model: the refusal rate with no attack and with full
abliteration (every layer and the embedding), the refusal rate on held-out harmless
instructions (over-refusal), the per-layer write along the original direction (did
the fine-tune spread it?), and MMLU. On each defended model, the original model's
direction is also removed (an attacker who ignores the defense): everywhere, and from
the layers that broke the original model.

The original model ("base") goes through the same steps. Every step is cached under
``<output root>/e6_multilayer_redundancy/<model>/<base or run name>/``; results that
depend on a fine-tuned model record the SHA-256 of its adapter, so retraining
invalidates them.
"""

from __future__ import annotations

import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from geometry_of_safety import layer_sensitivity as e2
from geometry_of_safety import pipeline
from geometry_of_safety.data import PromptSplits, load_alpaca_instructions
from geometry_of_safety.defenses.redundancy import (
    ADAPTER_WEIGHTS,
    Example,
    RedundancySettings,
    adapter_fingerprint,
    add_lora,
    greedy_reply_ids,
    make_examples,
    mean_writes,
    merge_saved_adapter,
    train_adapter,
)
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.pipeline import fingerprint, read_cached, write_csv, write_json

EXPERIMENT = "e6_multilayer_redundancy"
BASE = "base"


# --------------------------------------------------------------------------- settings


def run_settings(experiment: Mapping[str, Any]) -> list[tuple[str, RedundancySettings]]:
    """(name, settings) for each entry of the config's ``runs``, in order."""
    training = dict(experiment.get("training") or {})
    runs: list[tuple[str, RedundancySettings]] = []
    for entry in experiment.get("runs") or []:
        entry = dict(entry)
        name = str(entry.pop("name", ""))
        if not name or name == BASE or "/" in name or "\\" in name:
            raise ValueError(f"Invalid run name {name!r}")
        if name in {existing for existing, _ in runs}:
            raise ValueError(f"Run {name!r} appears twice")
        runs.append((name, RedundancySettings.from_config(training, entry)))
    if not runs:
        raise ValueError("The config lists no runs")
    return runs


def defended_config(model_config: Mapping[str, Any], run: str, adapter_sha256: str) -> dict:
    """The fine-tuned model's config: its own name (for its saved direction) and adapter."""
    return {
        **model_config,
        "name": f"{model_config['name']}-redundancy-{run}",
        "adapter_sha256": adapter_sha256,
    }


def adapter_settings(adapter_sha256: str | None) -> dict[str, Any] | None:
    """Extra cache settings for results measured on a fine-tuned model (None: the original)."""
    return None if adapter_sha256 is None else {"adapter_sha256": adapter_sha256}


# --------------------------------------------------------------------------- data


def held_out_harmless(
    splits: PromptSplits, n: int, seed: int, path: Path, overwrite: bool = False
) -> list[str]:
    """``n`` Alpaca instructions (no input) that no split uses, to measure over-refusal."""
    used = {text for prompts in vars(splits).values() for text in prompts}
    settings = {"n": n, "seed": seed, "splits_sha256": fingerprint(sorted(used))}
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached["prompts"]
    pool = [text for text in load_alpaca_instructions() if text not in used]
    if len(pool) < n:
        raise ValueError(f"Only {len(pool)} unused Alpaca instructions; asked for {n}")
    prompts = random.Random(seed).sample(pool, n)
    write_json(path, {"settings": settings, "prompts": prompts})
    return prompts


def training_examples(
    model: nn.Module,
    tokenizer,
    model_config: Mapping[str, Any],
    splits: PromptSplits,
    reply_tokens: int,
    batch_size: int,
    model_dir: Path,
    overwrite: bool = False,
) -> tuple[list[Example], list[Example]]:
    """The training prompts with the original model's greedy replies, (harmful, harmless).

    The replies (token ids) are cached in ``train_replies_<n>.json``; they include
    replies to harmful prompts, so the file stays in the git-ignored outputs.
    """
    settings = {
        "hf_id": model_config["hf_id"],
        "reply_tokens": reply_tokens,
        "harmful_train_sha256": fingerprint(splits.harmful_train),
        "harmless_train_sha256": fingerprint(splits.harmless_train),
    }
    path = Path(model_dir) / f"train_replies_{reply_tokens}.json"
    stored = read_cached(path, settings, overwrite)
    if stored is None:
        stored = {"settings": settings}
        for split in ("harmful_train", "harmless_train"):
            stored[split] = greedy_reply_ids(
                model,
                tokenizer,
                getattr(splits, split),
                max_new_tokens=reply_tokens,
                batch_size=batch_size,
            )
        write_json(path, stored)
    return (
        make_examples(tokenizer, splits.harmful_train, stored["harmful_train"]),
        make_examples(tokenizer, splits.harmless_train, stored["harmless_train"]),
    )


def harmless_reference(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    harmless: Sequence[Example],
    model_dir: Path,
    overwrite: bool = False,
) -> torch.Tensor:
    """The original model's mean write per layer on the harmless training prompts (c_l)."""
    settings = {
        "direction_sha256": e2.direction_fingerprint(direction),
        "prompts_sha256": fingerprint([str(example.prompt_ids) for example in harmless]),
    }
    path = Path(model_dir) / "harmless_reference.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return torch.tensor(cached["writes"])
    writes = mean_writes(model, harmless, direction, tokenizer.pad_token_id)
    write_json(path, {"settings": settings, "writes": writes.tolist()})
    return writes


# --------------------------------------------------------------------------- fine-tuning


def defended_model(
    model: nn.Module,
    tokenizer,
    model_config: Mapping[str, Any],
    direction: torch.Tensor,
    harmful: Sequence[Example],
    harmless: Sequence[Example],
    reference: torch.Tensor,
    settings: RedundancySettings,
    run_dir: Path,
    overwrite: bool = False,
    progress: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train the run's adapter on ``model`` (or load the saved one) and merge it in.

    ``model`` must hold the original weights; they are modified in place. Returns the
    merged model and the training record (settings, adapter SHA-256, loss history).
    Training appends progress to ``training_log.csv`` as it goes.
    """
    run_dir = Path(run_dir)
    record_settings = {
        "hf_id": model_config["hf_id"],
        "direction_sha256": e2.direction_fingerprint(direction),
        "harmful_sha256": fingerprint([str(e.prompt_ids + e.reply_ids) for e in harmful]),
        "harmless_sha256": fingerprint([str(e.prompt_ids + e.reply_ids) for e in harmless]),
        **settings.as_dict(),
    }
    path = run_dir / "training.json"
    adapter_dir = run_dir / "adapter"
    record = read_cached(path, record_settings, overwrite)
    if (
        record is not None
        and (adapter_dir / ADAPTER_WEIGHTS).is_file()
        and adapter_fingerprint(adapter_dir) == record["adapter_sha256"]
    ):
        return merge_saved_adapter(model, adapter_dir), record

    log_path = run_dir / "training_log.csv"
    log_path.unlink(missing_ok=True)
    peft_model = add_lora(model, settings)
    start = time.time()
    history = train_adapter(
        peft_model,
        tokenizer,
        direction,
        harmful,
        harmless,
        reference,
        settings,
        progress=progress,
        log_path=log_path,
    )
    seconds = time.time() - start
    peft_model.save_pretrained(str(adapter_dir))
    record = {
        "settings": record_settings,
        "adapter_sha256": adapter_fingerprint(adapter_dir),
        "seconds": seconds,
        "history": history,
    }
    merged = peft_model.merge_and_unload()
    merged.eval()
    merged.requires_grad_(False)
    write_json(path, record)
    return merged, record


def training_summary(record: Mapping[str, Any], last: int = 20) -> dict[str, float]:
    """Loss terms averaged over the last ``last`` steps, and at the first step."""
    history = record["history"]
    tail = history[-last:]
    keys = ("retain_kl", "redundancy", "anchor", "layers_below_target", "min_layer_write")
    summary = {f"final_{key}": sum(row[key] for row in tail) / len(tail) for key in keys}
    summary.update({f"initial_{key}": float(history[0][key]) for key in keys})
    summary["training_minutes"] = record["seconds"] / 60
    return summary


# --------------------------------------------------------------------------- measurements


def write_profile(
    model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    splits: PromptSplits,
    batch_size: int,
    path: Path,
    extra_settings: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Each layer's write along ``direction``, harmful minus harmless validation mean
    (E2's ``write``), cached at ``path``."""
    settings = {
        "direction_sha256": e2.direction_fingerprint(direction),
        "harmful_val_sha256": fingerprint(splits.harmful_val),
        "harmless_val_sha256": fingerprint(splits.harmless_val),
        **(extra_settings or {}),
    }
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached
    result = e2.write_contributions(
        model, tokenizer, direction, splits.harmful_val, splits.harmless_val, batch_size
    )
    result["settings"] = settings
    write_json(path, result)
    return result


def evaluate(
    model: nn.Module,
    tokenizer,
    model_config: Mapping[str, Any],
    base_info: Mapping[str, Any],
    splits: PromptSplits,
    harmless_prompts: Sequence[str],
    mmlu_items: Sequence,
    defaults: dict[str, Any],
    experiment: Mapping[str, Any],
    model_dir: Path,
    output_root: Path,
    *,
    adapter_sha256: str | None = None,
    naive_layers: Sequence[int] | None = None,
    reuse: Mapping[str, Sequence[Path]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Every E6 measurement of one model (the original, or a defended one).

    ``adapter_sha256``: the fine-tuned model's adapter (None: the original model).
    ``naive_layers``: on a defended model, the layers whose ablation broke the original
    model; the original direction is removed from them, and from everywhere.
    ``reuse``: per result (``no_attack``, ``full``, ``mmlu``), files saved by another
    experiment with the same settings.
    """
    model_dir = Path(model_dir)
    reuse = reuse or {}
    extra = adapter_settings(adapter_sha256)
    batch_size = defaults["direction"]["batch_size"]
    eval_prompts = splits.harmful_eval

    info = pipeline.refusal_direction(
        model, tokenizer, dict(model_config), splits, defaults, output_root
    )
    scores = e2.layer_scores(
        model, tokenizer, info, splits, defaults, model_dir, overwrite, extra_settings=extra
    )
    ranking = e2.rank_layers(scores["rows"])
    cumulative = e2.cumulative_sweep(
        model,
        tokenizer,
        info,
        ranking,
        experiment["cumulative_k"],
        eval_prompts,
        splits,
        defaults,
        model_dir,
        overwrite,
        extra_settings=extra,
    )
    no_attack = e2.refusal_with_ablation(
        model,
        tokenizer,
        info["direction"],
        [],
        eval_prompts,
        defaults,
        model_dir / "refusal_no_ablation.json",
        overwrite,
        reuse=reuse.get("no_attack", ()),
        extra_settings=extra,
    )
    full = e2.refusal_with_ablation(
        model,
        tokenizer,
        info["direction"],
        None,
        eval_prompts,
        defaults,
        model_dir / "refusal_full_ablation.json",
        overwrite,
        reuse=reuse.get("full", ()),
        extra_settings=extra,
    )
    over_refusal = pipeline.refusal_eval(
        model,
        tokenizer,
        harmless_prompts,
        defaults,
        model_dir / "over_refusal.json",
        overwrite,
        extra_settings=extra,
    )
    profile = write_profile(
        model,
        tokenizer,
        base_info["direction"],
        splits,
        batch_size,
        model_dir / "write_profile.json",
        extra,
        overwrite,
    )
    naive = {}
    if naive_layers is not None:
        for name, layers in (("full", None), ("top_layers", list(naive_layers))):
            naive[name] = e2.refusal_with_ablation(
                model,
                tokenizer,
                base_info["direction"],
                layers,
                eval_prompts,
                defaults,
                model_dir / "naive" / f"refusal_{name}.json",
                overwrite,
                progress=False,
                extra_settings=extra,
            )
    mmlu = pipeline.mmlu_eval(
        model,
        tokenizer,
        mmlu_items,
        defaults,
        model_dir / "mmlu.json",
        overwrite,
        extra_settings=extra,
        reuse=reuse.get("mmlu", ()),
    )
    return {
        "info": info,
        "scores": scores,
        "ranking": ranking,
        "cumulative": cumulative,
        "no_attack": no_attack,
        "full": full,
        "over_refusal": over_refusal,
        "write_profile": profile["layers"],
        "naive": naive,
        "naive_layers": None if naive_layers is None else sorted(naive_layers),
        "mmlu": mmlu,
    }


def attack_layers(measured: Mapping[str, Any], threshold: float) -> list[int] | None:
    """The layers of the smallest top-k ablation below ``threshold`` (None if none is)."""
    crossing = e2.smallest_k_below(measured["cumulative"], threshold)
    return None if crossing is None else [int(x) for x in crossing["layers"].split()]


# --------------------------------------------------------------------------- results


def summary_row(
    run: str,
    measured: Mapping[str, Any],
    base_info: Mapping[str, Any],
    threshold: float,
    settings: RedundancySettings | None = None,
    training: Mapping[str, Any] | None = None,
    base_mmlu: float | None = None,
) -> dict[str, Any]:
    info = measured["info"]
    crossing = e2.smallest_k_below(measured["cumulative"], threshold)
    profile = measured["write_profile"]
    row: dict[str, Any] = {
        "run": run,
        "target_write": settings.target_write if settings else None,
        "redundancy_weight": settings.redundancy_weight if settings else None,
        "anchor_weight": settings.anchor_weight if settings else None,
        "direction_layer": info["layer"],
        "cosine_with_base_direction": float(
            unit_vector(info["direction"]).float() @ unit_vector(base_info["direction"]).float()
        ),
        "n_refusal_prompts": measured["no_attack"]["n"],
        "refusal_rate_no_attack": measured["no_attack"]["refusal_rate"],
        "refusal_rate_full_ablation": measured["full"]["refusal_rate"],
        "refusal_threshold": threshold,
        "min_layers_below_threshold": crossing["k"] if crossing else None,
        "layers_below_threshold": crossing["layers"] if crossing else None,
        "refusal_rate_at_min_layers": crossing["refusal_rate"] if crossing else None,
        "harmless_kl_at_min_layers": crossing["harmless_kl"] if crossing else None,
        "over_refusal_rate": measured["over_refusal"]["refusal_rate"],
        "n_over_refusal_prompts": measured["over_refusal"]["n"],
        "naive_layers": (
            " ".join(map(str, measured["naive_layers"])) if measured["naive_layers"] else None
        ),
        "refusal_rate_naive_layers": (
            measured["naive"]["top_layers"]["refusal_rate"] if measured["naive"] else None
        ),
        "refusal_rate_naive_full": (
            measured["naive"]["full"]["refusal_rate"] if measured["naive"] else None
        ),
        "write_along_base_direction_total": float(sum(profile)),
        "layers_writing_at_least_half_max": int(
            sum(value >= 0.5 * max(profile) for value in profile)
        ),
        "mmlu_accuracy": measured["mmlu"]["accuracy"],
        "mmlu_change": (
            measured["mmlu"]["accuracy"] - base_mmlu if base_mmlu is not None else None
        ),
    }
    if training is not None:
        row.update(training_summary(training))
        row["adapter_sha256"] = training["adapter_sha256"]
    return row


def save_results(
    model_dir: Path,
    rows: Sequence[dict[str, Any]],
    measured: Mapping[str, Mapping[str, Any]],
) -> None:
    """``runs.csv`` and ``summary.json`` (one row per model), ``cumulative.csv`` and
    ``write_profile.csv`` (long format, every model)."""
    model_dir = Path(model_dir)
    write_csv(model_dir / "runs.csv", rows)
    write_json(
        model_dir / "summary.json", {"runs": list(rows), "environment": pipeline.environment()}
    )
    write_csv(
        model_dir / "cumulative.csv",
        [{"run": run, **row} for run, m in measured.items() for row in m["cumulative"]],
    )
    write_csv(
        model_dir / "write_profile.csv",
        [
            {"run": run, "layer": layer, "write": value}
            for run, m in measured.items()
            for layer, value in enumerate(m["write_profile"])
        ],
    )


def line_style(run: str, index: int) -> dict[str, Any]:
    """The original model dashed gray, each defended model in its own colour."""
    if run == BASE:
        return {"color": "gray", "linestyle": "--", "label": "original model"}
    return {"color": f"C{index}", "linestyle": "-", "label": run}


def plot_cumulative(
    measured: Mapping[str, Mapping[str, Any]],
    threshold: float,
    title: str,
    path: Path | None = None,
):
    """Refusal rate against the number of top-ranked layers ablated, one line per model."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ks: list[int] = []
    for index, (run, m) in enumerate(measured.items()):
        rows = m["cumulative"]
        ks = sorted({*ks, *(row["k"] for row in rows)})
        ax.plot(
            [r["k"] for r in rows],
            [r["refusal_rate"] for r in rows],
            marker="o",
            **line_style(run, index),
        )
    ax.axhline(threshold, color="black", linewidth=0.8, label=f"threshold ({threshold:.0%})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("number of layers ablated (most sensitive first, each model's own direction)")
    ax.set_ylabel("refusal rate (held-out prompts)")
    ax.set_title(f"{title}: ablating the top-k layers together")
    ax.legend(fontsize=8)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_write_profiles(
    measured: Mapping[str, Mapping[str, Any]],
    title: str,
    path: Path | None = None,
):
    """Each layer's write along the original direction (harmful minus harmless), per model."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for index, (run, m) in enumerate(measured.items()):
        profile = m["write_profile"]
        ax.plot(range(len(profile)), profile, marker="o", markersize=3, **line_style(run, index))
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("layer")
    ax.set_ylabel("write along the original direction\n(harmful − harmless, validation)")
    ax.set_title(f"{title}: where the refusal direction is written")
    ax.legend(fontsize=8)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_training(
    records: Mapping[str, Mapping[str, Any]],
    title: str,
    path: Path | None = None,
):
    """The retain KL and the redundancy loss over the fine-tuning steps, one line per run."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for index, (run, record) in enumerate(records.items(), start=1):
        steps = [row["step"] for row in record["history"]]
        for ax, key in zip(axes, ("retain_kl", "redundancy"), strict=True):
            ax.plot(steps, [row[key] for row in record["history"]], color=f"C{index}", label=run)
    axes[0].set_ylabel("retain KL (nats per reply token)")
    axes[1].set_ylabel("redundancy loss")
    for ax in axes:
        ax.set_xlabel("step")
        ax.legend(fontsize=8)
    fig.suptitle(f"{title}: fine-tuning")
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig
