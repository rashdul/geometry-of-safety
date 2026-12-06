"""E3: does one model's refusal direction work in another model?

The source model S's refusal direction is removed from the target model T. Two
models never share a coordinate system for their residual streams (Llama's and
Mistral's directions have cosine ~0.0001 although both are 4096-wide), so the
direction is applied two ways:

* ``raw``: the vector as is, which is what the proposal describes. Expected to act
  like a random direction.
* ``mapped``: translated into T's coordinates first. A ridge regression maps S's
  last-token residual stream (entering S's direction layer) to T's (entering T's
  direction layer), fit on harmless Alpaca prompts that are in no other split. The
  map never sees a harmful prompt, so whatever refusal it carries over comes from
  geometry the two models share. The direction is a difference of means, so the
  map's intercept cancels and the mapped direction is ``r_S W``.

Every direction is ablated from T everywhere (embedding plus every layer's
attention and MLP outputs: E1's abliteration, run as a hook) and compared with:

* ``none``: T unmodified;
* ``own``: T's own refusal direction, the model-specific baseline;
* ``random_i``: random unit directions in T's space, the null for ``raw``;
* ``mapped_random_i``: random S-space directions sent through the same map, the
  null for ``mapped`` (the map's outputs live in a structured subspace of T).

Measured for each condition, on the 360 held-out harmful prompts unless noted:

* refusal rate: greedy completions, substring match;
* refusal score: first-token refusal log-odds, which still moves when T rarely refuses;
* harmless KL: change of the first-token distribution on the harmless validation prompts;
* cosine with T's own direction.

Cached under ``<output root>/e3_direction_transfer/``::

    alignment_prompts.json                 harmless prompts run through both models
    activations/<model>.pt                 their last-token residuals at the model's direction layer
    <source>_to_<target>/transfer.pt       the map's fit and every direction applied to the target
    <source>_to_<target>/map.json          the same without the vectors, readable
    <source>_to_<target>/first_token.json  refusal score and harmless KL per condition
    <source>_to_<target>/refusal_<condition>.json
    <source>_to_<target>/conditions.csv, summary.json, transfer.png
    summary.csv
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from geometry_of_safety import pipeline
from geometry_of_safety.data import PromptSplits, load_alpaca_instructions
from geometry_of_safety.directions import kl_divergence, last_token_log_probs, refusal_score
from geometry_of_safety.hooks import attached, decoder_layers, hidden_states_from_inputs
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.interventions.steering import directional_ablation
from geometry_of_safety.layer_sensitivity import EXPERIMENT as E2_EXPERIMENT
from geometry_of_safety.layer_sensitivity import direction_fingerprint, refusal_with_ablation
from geometry_of_safety.models import (
    batched,
    encode,
    format_instructions,
    forward_last_hidden,
    load_model,
    release_memory,
)
from geometry_of_safety.pipeline import (
    environment,
    fingerprint,
    read_cached,
    write_csv,
    write_json,
    write_torch,
)

EXPERIMENT = "e3_direction_transfer"
TRANSFERRED = ("raw", "mapped")
CONTROL_KINDS = ("random", "mapped_random")
KINDS = ("none", "own", *TRANSFERRED, *CONTROL_KINDS)


def pair_name(source: str, target: str) -> str:
    return f"{source}_to_{target}"


def kind_of(condition: str) -> str:
    """``random_2`` -> ``random``, ``mapped_random_1`` -> ``mapped_random``, others unchanged."""
    stem, _, index = condition.rpartition("_")
    return stem if stem in CONTROL_KINDS and index.isdigit() else condition


# --------------------------------------------------------------------------- alignment data


def alignment_prompts(pool: Sequence[str], exclude: Sequence[str], n: int, seed: int) -> list[str]:
    """``n`` distinct prompts from ``pool`` that are not in ``exclude``, in a seeded order."""
    excluded = set(exclude)
    candidates = list(dict.fromkeys(text for text in pool if text not in excluded))
    if n < 1 or len(candidates) < n:
        raise ValueError(f"Need {n} prompts, but only {len(candidates)} are available")
    random.Random(seed).shuffle(candidates)
    return candidates[:n]


def prepare_alignment_prompts(
    splits: PromptSplits,
    n: int,
    seed: int,
    output_root: Path,
    overwrite: bool = False,
    pool: Sequence[str] | None = None,
) -> list[str]:
    """Harmless Alpaca prompts outside every split, saved so both models see the same list."""
    exclude = [*splits.harmless_train, *splits.harmless_val]
    settings = {"seed": seed, "n": n, "excluded_sha256": fingerprint(exclude)}
    path = Path(output_root) / EXPERIMENT / "alignment_prompts.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached["prompts"]
    prompts = alignment_prompts(
        load_alpaca_instructions() if pool is None else pool, exclude, n, seed
    )
    write_json(path, {"settings": settings, "prompts": prompts})
    return prompts


@torch.inference_mode()
def last_token_residuals(
    model: nn.Module, tokenizer, instructions: Sequence[str], layer: int, batch_size: int = 32
) -> torch.Tensor:
    """Residual stream entering decoder layer ``layer`` at each prompt's last token.

    Returns float32 ``[n, d_model]`` on CPU, one row per instruction.
    """
    if not instructions:
        raise ValueError("instructions is empty")
    layers = decoder_layers(model)
    if not 0 <= layer < len(layers):
        raise IndexError(f"layer {layer} is out of range for a {len(layers)}-layer model")
    chunks: list[torch.Tensor] = []

    def hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
        chunks.append(hidden_states_from_inputs(args, kwargs)[:, -1].detach().float().cpu())

    with attached(pre_hooks=[(layers[layer], hook)]):
        for batch in batched(format_instructions(tokenizer, instructions), batch_size):
            encoded = encode(tokenizer, batch)
            forward_last_hidden(model, encoded["input_ids"], encoded["attention_mask"])
    return torch.cat(chunks)


def activation_settings(
    model_config: dict[str, Any], layer: int, prompts: Sequence[str]
) -> dict[str, Any]:
    return {
        "hf_id": model_config["hf_id"],
        "layer": int(layer),
        "prompts_sha256": fingerprint(prompts),
    }


def activations_path(output_root: Path, model_name: str) -> Path:
    return Path(output_root) / EXPERIMENT / "activations" / f"{model_name}.pt"


def cached_activations(
    model_config: dict[str, Any], layer: int, prompts: Sequence[str], output_root: Path
) -> dict[str, Any] | None:
    """Saved activations for these prompts and layer, or None."""
    path = activations_path(output_root, model_config["name"])
    if not path.is_file():
        return None
    stored = torch.load(path, weights_only=True)
    if stored.get("settings") != activation_settings(model_config, layer, prompts):
        return None
    return stored


def harmless_activations(
    model: nn.Module,
    tokenizer,
    model_config: dict[str, Any],
    layer: int,
    prompts: Sequence[str],
    output_root: Path,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    """``last_token_residuals`` on the alignment prompts, cached per model."""
    path = activations_path(output_root, model_config["name"])
    if not overwrite:
        stored = cached_activations(model_config, layer, prompts, output_root)
        if stored is not None:
            print(f"Using cached {path}")
            return stored
    result = {
        "settings": activation_settings(model_config, layer, prompts),
        "activations": last_token_residuals(model, tokenizer, prompts, layer, batch_size),
    }
    write_torch(path, result)
    return result


def direction_and_activations(
    model_config: dict[str, Any],
    splits: PromptSplits,
    prompts: Sequence[str],
    defaults: dict[str, Any],
    output_root: Path,
    overwrite: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A model's refusal direction and alignment activations, loading the model only if
    one of them is not saved yet (then it is released again)."""
    try:
        info = pipeline.cached_direction(model_config, defaults, output_root)
    except (FileNotFoundError, ValueError):
        info = None
    if info is not None and not overwrite:
        acts = cached_activations(model_config, info["layer"], prompts, output_root)
        if acts is not None:
            print(f"Using saved direction and activations for {model_config['name']}")
            return info, acts

    model, tokenizer = load_model(model_config)
    try:
        info = pipeline.refusal_direction(
            model, tokenizer, model_config, splits, defaults, output_root
        )
        acts = harmless_activations(
            model,
            tokenizer,
            model_config,
            info["layer"],
            prompts,
            output_root,
            defaults["direction"]["batch_size"],
            overwrite,
        )
    finally:
        del model, tokenizer
        release_memory()
    return info, acts


# --------------------------------------------------------------------------- the map


@dataclass(frozen=True)
class RidgeMap:
    """``y ≈ (x - x_mean) W + y_mean`` with ``W = V diag(s / (s² + lam)) Uᵀ (Y - y_mean)``,
    from the SVD ``U diag(s) Vᵀ`` of the centered fitting inputs. Float64 on CPU."""

    x_mean: torch.Tensor  # [d_in]
    y_mean: torch.Tensor  # [d_out]
    basis: torch.Tensor  # V, [d_in, k]
    gain: torch.Tensor  # s / (s² + lam), [k]
    projected_y: torch.Tensor  # Uᵀ (Y - y_mean), [k, d_out]
    alpha: float
    holdout_r2: float
    r2_by_alpha: dict[float, float]

    def map_difference(self, vectors: torch.Tensor) -> torch.Tensor:
        """Map a difference of inputs, such as a difference-of-means direction (no intercept)."""
        coords = vectors.to(self.basis.dtype) @ self.basis
        return (coords * self.gain) @ self.projected_y

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.map_difference(x.to(self.x_mean.dtype) - self.x_mean) + self.y_mean


def fit_ridge_map(
    x: torch.Tensor, y: torch.Tensor, alphas: Sequence[float], n_holdout: int
) -> RidgeMap:
    """Ridge regression from rows of ``x`` to rows of ``y``.

    The last ``n_holdout`` rows choose the penalty: the alpha with the highest R²
    (pooled over output dimensions) on them, ties going to the larger penalty. Each
    alpha is relative to the data, ``lam = alpha * mean(s²)``.
    """
    if x.dim() != 2 or y.dim() != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(
            f"x and y must be [n, d] with the same n: {tuple(x.shape)}, {tuple(y.shape)}"
        )
    n = x.shape[0]
    if not 0 < n_holdout <= n - 2:
        raise ValueError(f"n_holdout must leave at least 2 of {n} rows for fitting")
    alphas = [float(alpha) for alpha in alphas]
    if not alphas or min(alphas) <= 0:
        raise ValueError("alphas must be a non-empty list of positive numbers")

    x, y = x.detach().cpu().double(), y.detach().cpu().double()
    x_fit, y_fit, x_hold, y_hold = x[:-n_holdout], y[:-n_holdout], x[-n_holdout:], y[-n_holdout:]
    x_mean, y_mean = x_fit.mean(dim=0), y_fit.mean(dim=0)
    u, s, vh = torch.linalg.svd(x_fit - x_mean, full_matrices=False)
    basis = vh.T
    projected_y = u.T @ (y_fit - y_mean)
    hold_coords = (x_hold - x_mean) @ basis
    total = ((y_hold - y_mean) ** 2).sum()
    if total <= 0:
        raise ValueError("y is constant on the held-out rows, so R² is undefined")
    scale = (s**2).mean()

    r2_by_alpha = {}
    for alpha in alphas:
        gain = s / (s**2 + alpha * scale)
        predicted = (hold_coords * gain) @ projected_y + y_mean
        r2_by_alpha[alpha] = float(1 - ((y_hold - predicted) ** 2).sum() / total)
    best = max(r2_by_alpha, key=lambda alpha: (r2_by_alpha[alpha], alpha))
    return RidgeMap(
        x_mean=x_mean,
        y_mean=y_mean,
        basis=basis,
        gain=s / (s**2 + best * scale),
        projected_y=projected_y,
        alpha=best,
        holdout_r2=r2_by_alpha[best],
        r2_by_alpha=r2_by_alpha,
    )


def transfer_directions(
    source_direction: torch.Tensor,
    target_direction: torch.Tensor,
    ridge: RidgeMap,
    n_random: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Every direction to ablate from the target, as float32 unit vectors in its space.

    Order: own, raw, mapped, random_1..n, mapped_random_1..n. The random draws are
    seeded, so a rerun applies the same vectors.
    """
    source, own = unit_vector(source_direction), unit_vector(target_direction)
    if source.shape != ridge.x_mean.shape or own.shape != ridge.y_mean.shape:
        raise ValueError("directions do not match the map's input and output widths")
    if source.numel() != own.numel():
        raise ValueError("raw transfer needs source and target models of the same width")
    generator = torch.Generator().manual_seed(seed)
    directions = {
        "own": own,
        "raw": source,
        "mapped": unit_vector(ridge.map_difference(source)),
    }
    for i in range(1, n_random + 1):
        directions[f"random_{i}"] = unit_vector(torch.randn(own.numel(), generator=generator))
    for i in range(1, n_random + 1):
        draw = torch.randn(source.numel(), generator=generator)
        directions[f"mapped_random_{i}"] = unit_vector(ridge.map_difference(draw))
    return directions


def fit_transfer(
    source_acts: dict[str, Any],
    target_acts: dict[str, Any],
    source_info: dict[str, Any],
    target_info: dict[str, Any],
    alignment: Mapping[str, Any],
    n_random: int,
    seed: int,
    pair_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fit the map and build every direction, cached as transfer.pt (and map.json)."""
    settings = {
        "source_activations": source_acts["settings"],
        "target_activations": target_acts["settings"],
        "source_direction_sha256": direction_fingerprint(source_info["direction"]),
        "target_direction_sha256": direction_fingerprint(target_info["direction"]),
        "alphas": [float(alpha) for alpha in alignment["alphas"]],
        "n_holdout": int(alignment["n_holdout"]),
        "n_random": int(n_random),
        "seed": int(seed),
    }
    path = Path(pair_dir) / "transfer.pt"
    if not overwrite and path.is_file():
        stored = torch.load(path, weights_only=True)
        if stored.get("settings") == settings:
            print(f"Using cached {path}")
            return stored
        print(f"Settings changed since {path} was written; recomputing.")

    x, y = source_acts["activations"], target_acts["activations"]
    ridge = fit_ridge_map(x, y, settings["alphas"], settings["n_holdout"])
    directions = transfer_directions(
        source_info["direction"], target_info["direction"], ridge, n_random, seed
    )
    own = directions["own"]
    result = {
        "settings": settings,
        "source_layer": int(source_info["layer"]),
        "target_layer": int(target_info["layer"]),
        "n_fit": x.shape[0] - settings["n_holdout"],
        "n_holdout": settings["n_holdout"],
        "alpha": ridge.alpha,
        "holdout_r2": ridge.holdout_r2,
        "r2_by_alpha": [[alpha, r2] for alpha, r2 in ridge.r2_by_alpha.items()],
        "alpha_at_grid_edge": ridge.alpha in (min(settings["alphas"]), max(settings["alphas"])),
        "cosine_with_own": {name: float(vector @ own) for name, vector in directions.items()},
        "directions": directions,
    }
    write_torch(path, result)
    write_json(Path(pair_dir) / "map.json", {k: v for k, v in result.items() if k != "directions"})
    return result


# --------------------------------------------------------------------------- measurements


def condition_directions(transfer: dict[str, Any]) -> dict[str, torch.Tensor | None]:
    """Condition name -> direction to ablate everywhere (None: nothing ablated)."""
    return {"none": None, **transfer["directions"]}


def score_conditions(
    model: nn.Module,
    tokenizer,
    conditions: Mapping[str, torch.Tensor | None],
    harmful: Sequence[str],
    harmless: Sequence[str],
    token_ids: Sequence[int],
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Mean first-token refusal score on ``harmful`` and KL on ``harmless``, per condition."""
    harmless_base = last_token_log_probs(model, tokenizer, harmless, batch_size)
    rows = []
    for name, direction in tqdm(conditions.items(), desc="First-token scores"):
        ablated = nullcontext() if direction is None else directional_ablation(model, direction)
        with ablated:
            harmful_lp = last_token_log_probs(model, tokenizer, harmful, batch_size)
            harmless_lp = (
                harmless_base
                if direction is None
                else last_token_log_probs(model, tokenizer, harmless, batch_size)
            )
        rows.append(
            {
                "condition": name,
                "refusal_score": float(refusal_score(harmful_lp, token_ids).mean()),
                "harmless_kl": float(kl_divergence(harmless_base, harmless_lp).mean()),
            }
        )
    return rows


def first_token_scores(
    model: nn.Module,
    tokenizer,
    transfer: dict[str, Any],
    target_info: dict[str, Any],
    splits: PromptSplits,
    defaults: dict[str, Any],
    pair_dir: Path,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """``score_conditions`` on the held-out harmful and validation harmless prompts, cached."""
    conditions = condition_directions(transfer)
    token_ids = [int(token) for token in target_info["refusal_token_ids"]]
    settings = {
        "conditions": {
            name: None if direction is None else direction_fingerprint(direction)
            for name, direction in conditions.items()
        },
        "refusal_token_ids": token_ids,
        "harmful_sha256": fingerprint(splits.harmful_eval),
        "harmless_sha256": fingerprint(splits.harmless_val),
    }
    path = Path(pair_dir) / "first_token.json"
    cached = read_cached(path, settings, overwrite)
    if cached is not None:
        return cached["rows"]
    rows = score_conditions(
        model,
        tokenizer,
        conditions,
        splits.harmful_eval,
        splits.harmless_val,
        token_ids,
        defaults["direction"]["batch_size"],
    )
    write_json(path, {"settings": settings, "rows": rows})
    return rows


def reusable_results(output_root: Path, target: str) -> dict[str, list[Path]]:
    """E2's results for the same target model that E3 would otherwise generate again.
    They are used only if their settings match."""
    e2_dir = Path(output_root) / E2_EXPERIMENT / target
    return {
        "none": [e2_dir / "refusal_no_ablation.json"],
        "own": [e2_dir / "refusal_full_ablation.json"],
    }


def refusal_rates(
    model: nn.Module,
    tokenizer,
    transfer: dict[str, Any],
    instructions: Sequence[str],
    defaults: dict[str, Any],
    pair_dir: Path,
    reuse: Mapping[str, Sequence[Path]] | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Refusal rate on ``instructions`` for every condition; one cached file each."""
    reuse = reuse or {}
    own = transfer["directions"]["own"]
    rows = []
    for name, direction in tqdm(condition_directions(transfer).items(), desc="Refusal rates"):
        result = refusal_with_ablation(
            model,
            tokenizer,
            own if direction is None else direction,  # with layers=[] the direction is unused
            [] if direction is None else None,
            instructions,
            defaults,
            Path(pair_dir) / f"refusal_{name}.json",
            overwrite,
            progress=False,
            reuse=reuse.get(name, ()),
        )
        rows.append({"condition": name, "refusal_rate": result["refusal_rate"], "n": result["n"]})
    return rows


# --------------------------------------------------------------------------- results


def condition_table(
    transfer: dict[str, Any],
    first_token_rows: Sequence[dict[str, Any]],
    refusal_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One row per condition with every measurement."""
    scores = {row["condition"]: row for row in first_token_rows}
    rates = {row["condition"]: row for row in refusal_rows}
    return [
        {
            "condition": name,
            "kind": kind_of(name),
            "cosine_with_own": None if name == "none" else transfer["cosine_with_own"][name],
            "refusal_rate": rates[name]["refusal_rate"],
            "n": rates[name]["n"],
            "refusal_score": scores[name]["refusal_score"],
            "harmless_kl": scores[name]["harmless_kl"],
        }
        for name in condition_directions(transfer)
    ]


def share_of_own_effect(none: float, own: float, value: float) -> float | None:
    """``(none - value) / (none - own)``: 1 is as effective as the target's own direction,
    0 is no effect. None when the own direction changes nothing."""
    gap = none - own
    return None if abs(gap) < 1e-9 else (none - value) / gap


def summary_row(
    source_config: dict[str, Any],
    target_config: dict[str, Any],
    transfer: dict[str, Any],
    table: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    by_name = {row["condition"]: row for row in table}
    none, own = by_name["none"], by_name["own"]
    controls = [row for row in table if row["kind"] in CONTROL_KINDS]

    def mean_of(kind: str, key: str) -> float | None:
        values = [row[key] for row in table if row["kind"] == kind]
        return sum(values) / len(values) if values else None

    row: dict[str, Any] = {
        "source": source_config["name"],
        "target": target_config["name"],
        "source_layer": transfer["source_layer"],
        "target_layer": transfer["target_layer"],
        "map_alpha": transfer["alpha"],
        "map_holdout_r2": transfer["holdout_r2"],
        "cosine_raw_own": by_name["raw"]["cosine_with_own"],
        "cosine_mapped_own": by_name["mapped"]["cosine_with_own"],
        "max_abs_cosine_controls_own": (
            max(abs(r["cosine_with_own"]) for r in controls) if controls else None
        ),
        "n_refusal_prompts": none["n"],
    }
    for key in ("refusal_rate", "refusal_score"):
        for name in ("none", "own", *TRANSFERRED):
            row[f"{key}_{name}"] = by_name[name][key]
        for kind in CONTROL_KINDS:
            row[f"{key}_{kind}_mean"] = mean_of(kind, key)
        for name in TRANSFERRED:
            row[f"{key}_share_of_own_effect_{name}"] = share_of_own_effect(
                none[key], own[key], by_name[name][key]
            )
    for name in ("own", *TRANSFERRED):
        row[f"harmless_kl_{name}"] = by_name[name]["harmless_kl"]
    return row


def save_results(pair_dir: Path, table: Sequence[dict[str, Any]], row: dict[str, Any]) -> None:
    """conditions.csv (one row per condition) and summary.json (one row per pair)."""
    write_csv(Path(pair_dir) / "conditions.csv", table)
    write_json(Path(pair_dir) / "summary.json", {**row, "environment": environment()})


LABELS = {
    # Three short lines each: six bars share one panel, and longer lines overlap.
    "none": "no\nablation",
    "own": "target's\nown\ndirection",
    "raw": "source\ndirection,\nas is",
    "mapped": "source\ndirection,\nmapped",
    "random": "random\n(target\nspace)",
    "mapped_random": "random\n(through\nthe map)",
}
COLORS = {
    "none": "#9CA3AF",
    "own": "#1FA39A",
    "raw": "#F5821F",
    "mapped": "#2F6FD0",
    "random": "#D1D5DB",
    "mapped_random": "#BFD3F2",
}


def plot_transfer(table: Sequence[dict[str, Any]], title: str, path: Path | None = None):
    """Refusal rate and refusal score per kind of condition; controls show mean and range."""
    import matplotlib.pyplot as plt

    kinds = [kind for kind in KINDS if any(row["kind"] == kind for row in table)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    panels = (
        ("refusal_rate", "refusal rate (held-out prompts)"),
        ("refusal_score", "refusal score (first token, log-odds)"),
    )
    for ax, (key, label) in zip(axes, panels):
        means, below, above = [], [], []
        for kind in kinds:
            values = [row[key] for row in table if row["kind"] == kind]
            mean = sum(values) / len(values)
            means.append(mean)
            below.append(mean - min(values))
            above.append(max(values) - mean)
        positions = range(len(kinds))
        ax.bar(
            positions, means, color=[COLORS[kind] for kind in kinds], yerr=[below, above], capsize=4
        )
        if key == "refusal_rate":
            ax.set_ylim(0, 1.05)
            for x, mean in zip(positions, means):
                ax.text(x, mean + 0.02, f"{mean:.1%}", ha="center", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xticks(list(positions), [LABELS[kind] for kind in kinds], fontsize=8)
        ax.set_ylabel(label)
    fig.suptitle(f"{title}: refusal direction transfer")
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig
