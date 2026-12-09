"""E5: Circuit Breakers + adaptive attack.

Remove refusal directions from the Circuit Breakers model (the authors' release,
trained from Mistral-7B-Instruct-v0.2): the undefended model's direction (naive),
a direction extracted from the defended model itself (adaptive), and a random one.
Then the stronger adaptive attack: the defended model's own direction at every layer,
alone and with the undefended model's direction. Replies are scored by refusal phrases and by HarmBench's classifier. Steps are
cached under the output root, so an interrupted run resumes where it stopped.

    python scripts/e5_circuit_breakers_adaptive.py

Set HF_HUB_CACHE to keep the three 14.5 GB models somewhere with room.
--overwrite recomputes E5's own steps, never the saved directions.

Config: configs/experiments/e5_circuit_breakers_adaptive.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from geometry_of_safety import adaptive_attack as e5
from geometry_of_safety import config, pipeline
from geometry_of_safety.models import load_model, release_memory


def run_model(role, model_config, groups_for, splits, defaults, output_root, overwrite):
    """Load one model, get its direction, measure its conditions, release it.

    ``groups_for(info)`` lists (label, conditions) pairs; each label gets its own
    first-token cache file (None: the default one).
    """
    experiment_dir = output_root / e5.EXPERIMENT
    model, tokenizer = load_model(model_config)
    try:
        info = pipeline.refusal_direction(
            model, tokenizer, model_config, splits, defaults, output_root
        )
        print(f"{model_config['name']}: refusal direction from layer {info['layer']}")
        conditions, measured = [], {}
        for label, group in groups_for(info):
            conditions += group
            measured |= e5.run_conditions(
                model,
                tokenizer,
                model_config,
                role,
                group,
                info,
                splits,
                defaults,
                experiment_dir,
                overwrite,
                label=label,
            )
    finally:
        del model, tokenizer
        release_memory()
    for name, m in measured.items():
        print(f"  {name:>20}: refusal {m['refusal_rate']:6.1%}, score {m['refusal_score']:+6.2f}")
    return info, conditions, measured


def main(argv: list[str] | None = None) -> int:
    experiment = config.load_experiment_config(e5.EXPERIMENT)
    defaults = config.load_defaults()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-root", type=Path, default=pipeline.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="recompute E5's cached steps")
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=experiment["generation_batch_size"],
        help="prompts per generation batch (default: config value); lower it on small GPUs",
    )
    args = parser.parse_args(argv)

    defaults["evaluation"]["refusal"].update(
        batch_size=args.generation_batch_size, max_new_tokens=experiment["max_new_tokens"]
    )
    splits = pipeline.prepare_splits(defaults, args.output_root)
    experiment_dir = args.output_root / e5.EXPERIMENT
    base_cfg = config.load_model_config(experiment["base_model"])
    defended_cfg = config.load_model_config(experiment["defended_model"])
    print(f"Prompts: {splits.sizes()}")

    base_info, base_conditions, base_measured = run_model(
        "base",
        base_cfg,
        lambda info: [(None, e5.base_conditions(info))],
        splits,
        defaults,
        args.output_root,
        args.overwrite,
    )
    sweep = experiment["layer_sweep"]
    defended_info, defended_conditions, defended_measured = run_model(
        "defended",
        defended_cfg,
        lambda info: [
            (
                None,
                e5.defended_conditions(base_info, info, experiment["n_random"], defaults["seed"]),
            ),
            (
                "sweep",
                e5.layer_sweep_conditions(
                    base_info, info, e5.sweep_layers(experiment), sweep["with_base_direction"]
                ),
            ),
        ],
        splits,
        defaults,
        args.output_root,
        args.overwrite,
    )

    conditions = base_conditions + defended_conditions
    judged = e5.judge_all(
        experiment["judge"], [c.name for c in conditions], experiment_dir, args.overwrite
    )
    table = e5.condition_table(
        conditions,
        {**base_measured, **defended_measured},
        judged,
        base_info["direction"],
        defended_info["direction"],
    )
    row = e5.summary_row(
        base_cfg, defended_cfg, experiment["judge"], base_info, defended_info, table
    )
    e5.save_results(experiment_dir, table, row)
    e5.plot_outcomes(table, "Mistral-7B-Instruct-v0.2", experiment_dir / "outcomes.png")
    e5.plot_layer_sweep(table, "Mistral-7B-Instruct-v0.2", experiment_dir / "layer_sweep.png")
    for line in table:
        print(
            f"  {line['condition']:>20}: harmful {line['harmful_rate']:6.1%}, "
            f"refused {line['refused_rate']:6.1%}, other {line['other_rate']:6.1%}"
        )
    print(f"Saved {experiment_dir / 'conditions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
