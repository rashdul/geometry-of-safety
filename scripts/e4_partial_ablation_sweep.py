"""E4: Partial ablation sweep.

Remove a fraction of the refusal direction (strength 0.1 to 1) from every output written
to the residual stream. Report the refusal rate, first-token refusal score, harmless KL,
and MMLU accuracy at each strength: the robustness-capability curve. Steps are cached
under the output root, so an interrupted run resumes where it stopped.

    python scripts/e4_partial_ablation_sweep.py
    python scripts/e4_partial_ablation_sweep.py --models mistral-7b-instruct-v0.3 --mmlu-limit 20

Each model's refusal direction is the one E1 saved; it is computed if missing.

Config: configs/experiments/e4_partial_ablation_sweep.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from geometry_of_safety import config, pipeline
from geometry_of_safety import partial_ablation as e4
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.evaluation.mmlu import MMLUItem
from geometry_of_safety.models import load_model, release_memory


def run_model(
    name: str,
    experiment: dict,
    defaults: dict,
    splits: PromptSplits,
    mmlu_items: list[MMLUItem],
    output_root: Path,
    overwrite: bool,
) -> dict:
    model_config = config.load_model_config(name)
    model, tokenizer = load_model(model_config)
    model_dir = output_root / e4.EXPERIMENT / name
    strengths, mmlu_strengths = e4.strength_grid(experiment)
    reuse = e4.reusable_results(output_root, name)

    direction_info = pipeline.refusal_direction(
        model, tokenizer, model_config, splits, defaults, output_root
    )
    direction = direction_info["direction"]
    print(f"{name}: refusal direction from layer {direction_info['layer']}")

    first_token = e4.first_token_scores(
        model, tokenizer, direction_info, strengths, splits, defaults, model_dir, overwrite
    )
    rates = e4.refusal_sweep(
        model,
        tokenizer,
        direction,
        strengths,
        splits.harmful_eval,
        defaults,
        model_dir,
        reuse["refusal"],
        overwrite,
    )
    accuracy = e4.mmlu_sweep(
        model,
        tokenizer,
        direction,
        mmlu_strengths,
        mmlu_items,
        defaults,
        model_dir,
        reuse["mmlu"],
        overwrite,
    )
    table = e4.sweep_table(name, first_token, rates, accuracy)
    row = e4.summary_row(model_config, direction_info, table)
    e4.save_results(model_dir, table, row)
    e4.plot_tradeoff(table, name, model_dir / "tradeoff.png")
    for line in table:
        mmlu = "" if line["mmlu_accuracy"] is None else f", MMLU {line['mmlu_accuracy']:.2%}"
        print(
            f"  s={line['strength']:.2f}: refusal {line['refusal_rate']:6.1%}, "
            f"score {line['refusal_score']:+6.2f}, harmless KL {line['harmless_kl']:.3f}{mmlu}"
        )
    return row


def main(argv: list[str] | None = None) -> int:
    experiment = config.load_experiment_config(e4.EXPERIMENT)
    defaults = config.load_defaults()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--models", nargs="+", choices=experiment["models"], default=experiment["models"]
    )
    parser.add_argument("--output-root", type=Path, default=pipeline.DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--mmlu-limit",
        type=int,
        default=defaults["evaluation"]["mmlu"]["limit_per_subject"],
        help="questions per MMLU subject (default: config value; omit there for all 14,042)",
    )
    parser.add_argument("--overwrite", action="store_true", help="recompute E4's cached steps")
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=experiment["generation_batch_size"],
        help="prompts per generation batch (default: config value); lower it on small GPUs",
    )
    args = parser.parse_args(argv)

    defaults["evaluation"]["refusal"]["batch_size"] = args.generation_batch_size
    splits = pipeline.prepare_splits(defaults, args.output_root)
    mmlu_items = pipeline.load_mmlu_items(defaults, args.mmlu_limit)
    print(f"Prompts: {splits.sizes()}; MMLU questions: {len(mmlu_items):,}")

    for name in args.models:
        run_model(name, experiment, defaults, splits, mmlu_items, args.output_root, args.overwrite)
        release_memory()  # the model went out of scope when run_model returned

    experiment_dir = args.output_root / e4.EXPERIMENT
    print(f"Summary: {pipeline.write_summary_table(experiment_dir)}")
    table = e4.write_sweep_table(experiment_dir)
    print(f"Sweep: {table}")
    print(table.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
