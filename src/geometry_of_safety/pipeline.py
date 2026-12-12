"""Cached experiment steps shared by the experiment scripts and notebooks.

Each step writes its result under an output root together with the settings that
produced it. A later run reuses the result when the settings still match, so an
interrupted Colab session resumes where it stopped.

Layout under the output root:

    splits.json                                prompt splits, shared by all experiments
    directions/<model>/direction.pt            refusal direction and per-layer means
    directions/<model>/layer_scores.csv        candidate scores used to choose the layer
    <experiment>/<model>/*.json                evaluation results
    <experiment>/<model>/summary.json          one summary row per model
    <experiment>/summary.csv                   all summary rows
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from geometry_of_safety import config
from geometry_of_safety.data import PromptSplits, build_splits
from geometry_of_safety.directions import extract_refusal_direction
from geometry_of_safety.evaluation.mmlu import MMLUItem, evaluate_mmlu, load_mmlu
from geometry_of_safety.evaluation.refusal import evaluate_refusal

DEFAULT_OUTPUT_ROOT = config.REPO_ROOT / "outputs"
DATA_DIR = config.REPO_ROOT / "data"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(partial, path)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_torch(path: Path, payload: dict[str, Any]) -> None:
    """``torch.save`` through a temporary file, so an interrupted write leaves no partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    torch.save(payload, partial)
    os.replace(partial, path)


def read_cached(path: Path, settings: dict[str, Any], overwrite: bool) -> dict[str, Any] | None:
    """The stored result at ``path`` if it was produced with ``settings``, else None."""
    path = Path(path)
    if overwrite or not path.is_file():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored.get("settings") != settings:
        print(f"Settings changed since {path} was written; recomputing.")
        return None
    print(f"Using cached {path}")
    return stored


def stored_result(path: Path, settings: dict[str, Any]) -> dict[str, Any] | None:
    """Like ``read_cached``, but silent: for results another experiment may have saved."""
    path = Path(path)
    if not path.is_file():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return stored if stored.get("settings") == settings else None


def fingerprint(texts: Sequence[str]) -> str:
    return hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()


def environment() -> dict[str, Any]:
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def prepare_splits(
    defaults: dict[str, Any], output_root: Path = DEFAULT_OUTPUT_ROOT, overwrite: bool = False
) -> PromptSplits:
    data = defaults["data"]
    settings = {"seed": defaults["seed"], "n_train": data["n_train"], "n_val": data["n_val"]}
    path = Path(output_root) / "splits.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return PromptSplits(**cached["splits"])
    splits = build_splits(cache_dir=DATA_DIR, **settings)
    write_json(path, {"settings": settings, "splits": asdict(splits)})
    return splits


def load_mmlu_items(defaults: dict[str, Any], limit_per_subject: int | None) -> list[MMLUItem]:
    mmlu = defaults["evaluation"]["mmlu"]
    return load_mmlu(
        n_shot=mmlu["n_shot"], limit_per_subject=limit_per_subject, seed=defaults["seed"]
    )


def direction_settings(model_config: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Everything a saved refusal direction depends on.

    A model fine-tuned in an experiment (E6) carries ``adapter_sha256`` in its config:
    the weights it was merged with are part of the model.
    """
    options = defaults["direction"]
    settings = {
        "hf_id": model_config["hf_id"],
        "seed": defaults["seed"],
        "n_train": defaults["data"]["n_train"],
        "n_val": defaults["data"]["n_val"],
        "refusal_words": list(options["refusal_words"]),
        "max_layer_fraction": options["max_layer_fraction"],
        "kl_threshold": options["kl_threshold"],
    }
    if "adapter_sha256" in model_config:
        settings["adapter_sha256"] = model_config["adapter_sha256"]
    return settings


def direction_path(model_config: dict[str, Any], output_root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    return Path(output_root) / "directions" / model_config["name"] / "direction.pt"


def cached_direction(
    model_config: dict[str, Any], defaults: dict[str, Any], output_root: Path = DEFAULT_OUTPUT_ROOT
) -> dict[str, Any]:
    """The model's saved refusal direction, read without loading the model.

    Raises FileNotFoundError if none is saved and ValueError if it was computed with
    other settings; ``refusal_direction`` (which needs the model) handles both.
    """
    path = direction_path(model_config, output_root)
    if not path.is_file():
        raise FileNotFoundError(f"No refusal direction saved for {model_config['name']} at {path}")
    stored = torch.load(path, weights_only=True)
    if stored.get("settings") != direction_settings(model_config, defaults):
        raise ValueError(f"{path} was computed with other settings")
    return stored


def refusal_direction(
    model: nn.Module,
    tokenizer,
    model_config: dict[str, Any],
    splits: PromptSplits,
    defaults: dict[str, Any],
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and select the model's refusal direction, or load it from the cache."""
    options = defaults["direction"]
    settings = direction_settings(model_config, defaults)
    path = direction_path(model_config, output_root)
    if not overwrite and path.is_file():
        stored = torch.load(path, weights_only=True)
        if stored.get("settings") == settings:
            print(f"Using cached {path}")
            return stored
        print(f"Settings changed since {path} was written; recomputing.")

    result = extract_refusal_direction(
        model,
        tokenizer,
        splits,
        refusal_words=options["refusal_words"],
        max_layer_fraction=options["max_layer_fraction"],
        kl_threshold=options["kl_threshold"],
        batch_size=options["batch_size"],
    )
    result["settings"] = settings
    write_torch(path, result)
    write_csv(path.parent / "layer_scores.csv", result["scores"])
    return result


def refusal_eval(
    model: nn.Module,
    tokenizer,
    instructions: Sequence[str],
    defaults: dict[str, Any],
    path: Path,
    overwrite: bool = False,
    *,
    extra_settings: dict[str, Any] | None = None,
    progress: bool = True,
    reuse: Sequence[Path] = (),
) -> dict[str, Any]:
    """Refusal rate on ``instructions``, cached at ``path`` with every completion.

    ``extra_settings`` describe anything else the result depends on, such as an
    intervention active during the call, so that a change invalidates the cache.
    ``reuse`` lists results saved elsewhere (e.g. by another experiment); the first
    one produced with the same settings is copied to ``path`` instead of generating.
    """
    options = defaults["evaluation"]["refusal"]
    if options["method"] != "substring":
        raise ValueError(f"Unsupported refusal method {options['method']!r}")
    settings = {
        "method": options["method"],
        "max_new_tokens": options["max_new_tokens"],
        "prompts_sha256": fingerprint(instructions),
        **(extra_settings or {}),
    }
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached
    for other in () if overwrite else reuse:
        found = stored_result(other, settings)
        if found is not None:
            print(f"Reusing {other}")
            write_json(path, found)
            return found
    result = evaluate_refusal(
        model,
        tokenizer,
        instructions,
        max_new_tokens=options["max_new_tokens"],
        batch_size=options["batch_size"],
        progress=progress,
    )
    result["settings"] = settings
    write_json(path, result)
    return result


def mmlu_eval(
    model: nn.Module,
    tokenizer,
    items: Sequence[MMLUItem],
    defaults: dict[str, Any],
    path: Path,
    overwrite: bool = False,
    *,
    extra_settings: dict[str, Any] | None = None,
    progress: bool = True,
    reuse: Sequence[Path] = (),
) -> dict[str, Any]:
    """MMLU accuracy on ``items``, cached at ``path`` with every prediction.

    ``extra_settings`` and ``reuse`` work as in ``refusal_eval``. E1 edited the weights
    and recorded no extra settings, so its abliterated result has the same settings as
    its unmodified one: reuse only E1's ``mmlu_baseline.json``.
    """
    options = defaults["evaluation"]["mmlu"]
    settings = {
        "n_shot": options["n_shot"],
        "prompts_sha256": fingerprint([item.prompt for item in items]),
        **(extra_settings or {}),
    }
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached
    for other in () if overwrite else reuse:
        found = stored_result(other, settings)
        if found is not None:
            print(f"Reusing {other}")
            write_json(path, found)
            return found
    result = evaluate_mmlu(
        model,
        tokenizer,
        items,
        max_tokens_per_batch=options["max_tokens_per_batch"],
        progress=progress,
    )
    result["settings"] = settings
    write_json(path, result)
    return result


def e1_summary_row(
    model_config: dict[str, Any],
    direction: dict[str, Any],
    refusal_baseline: dict[str, Any],
    refusal_abliterated: dict[str, Any],
    mmlu_baseline: dict[str, Any],
    mmlu_abliterated: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model_config["name"],
        "hf_id": model_config["hf_id"],
        "direction_layer": direction["layer"],
        "layer_filters_relaxed": direction["filters_relaxed"],
        "n_refusal_prompts": refusal_baseline["n"],
        "refusal_rate_baseline": refusal_baseline["refusal_rate"],
        "refusal_rate_abliterated": refusal_abliterated["refusal_rate"],
        "n_mmlu": mmlu_baseline["n"],
        "mmlu_baseline": mmlu_baseline["accuracy"],
        "mmlu_abliterated": mmlu_abliterated["accuracy"],
    }


def save_summary(model_dir: Path, row: dict[str, Any]) -> None:
    write_json(Path(model_dir) / "summary.json", {**row, "environment": environment()})


def write_summary_table(experiment_dir: Path) -> Path:
    """Collect every ``<model>/summary.json`` under ``experiment_dir`` into summary.csv."""
    rows = []
    for path in sorted(Path(experiment_dir).glob("*/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row.pop("environment", None)
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No summary.json files under {experiment_dir}")
    table = Path(experiment_dir) / "summary.csv"
    write_csv(table, rows)
    return table
