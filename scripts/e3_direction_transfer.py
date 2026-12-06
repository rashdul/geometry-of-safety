"""E3: Direction transferability.

Remove one model's refusal direction from another model, as is and after mapping it
into the other model's coordinates with a linear map fit on harmless prompts only.
Compare with no ablation, the target's own direction, and random directions. Steps
are cached under the output root, so an interrupted run resumes where it stopped.

    python scripts/e3_direction_transfer.py
    python scripts/e3_direction_transfer.py --targets llama-3.1-8b-instruct

Each model's refusal direction is the one E1 and E2 saved; it is computed if missing.
--overwrite recomputes E3's own steps, never the saved directions.

Config: configs/experiments/e3_direction_transfer.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from geometry_of_safety import config, pipeline
from geometry_of_safety import direction_transfer as e3
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.models import load_model, release_memory


def run_pair(
    source: str,
    target: str,
    experiment: dict,
    defaults: dict,
    splits: PromptSplits,
    prompts: list[str],
    output_root: Path,
    overwrite: bool,
) -> dict:
    source_cfg, target_cfg = config.load_model_config(source), config.load_model_config(target)
    source_info, source_acts = e3.direction_and_activations(
        source_cfg, splits, prompts, defaults, output_root, overwrite
    )

    model, tokenizer = load_model(target_cfg)
    target_info = pipeline.refusal_direction(
        model, tokenizer, target_cfg, splits, defaults, output_root
    )
    target_acts = e3.harmless_activations(
        model,
        tokenizer,
        target_cfg,
        target_info["layer"],
        prompts,
        output_root,
        defaults["direction"]["batch_size"],
        overwrite,
    )
    pair_dir = output_root / e3.EXPERIMENT / e3.pair_name(source, target)
    transfer = e3.fit_transfer(
        source_acts,
        target_acts,
        source_info,
        target_info,
        experiment["alignment"],
        experiment["n_random"],
        defaults["seed"],
        pair_dir,
        overwrite,
    )
    print(
        f"{source} -> {target}: map R² {transfer['holdout_r2']:.3f} (alpha {transfer['alpha']:g}), "
        f"cosine with own direction: raw {transfer['cosine_with_own']['raw']:+.3f}, "
        f"mapped {transfer['cosine_with_own']['mapped']:+.3f}"
    )
    first_token = e3.first_token_scores(
        model, tokenizer, transfer, target_info, splits, defaults, pair_dir, overwrite
    )
    rates = e3.refusal_rates(
        model,
        tokenizer,
        transfer,
        splits.harmful_eval,
        defaults,
        pair_dir,
        e3.reusable_results(output_root, target),
        overwrite,
    )
    table = e3.condition_table(transfer, first_token, rates)
    row = e3.summary_row(source_cfg, target_cfg, transfer, table)
    e3.save_results(pair_dir, table, row)
    e3.plot_transfer(table, f"{source} → {target}", pair_dir / "transfer.png")
    for line in table:
        print(
            f"  {line['condition']:>16}: refusal {line['refusal_rate']:6.1%}, "
            f"score {line['refusal_score']:+6.2f}, harmless KL {line['harmless_kl']:.3f}"
        )
    return row


def main(argv: list[str] | None = None) -> int:
    experiment = config.load_experiment_config(e3.EXPERIMENT)
    defaults = config.load_defaults()
    targets = [pair["target"] for pair in experiment["pairs"]]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--targets", nargs="+", choices=targets, default=targets)
    parser.add_argument("--output-root", type=Path, default=pipeline.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="recompute E3's cached steps")
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=experiment["generation_batch_size"],
        help="prompts per generation batch (default: config value); lower it on small GPUs",
    )
    args = parser.parse_args(argv)

    defaults["evaluation"]["refusal"]["batch_size"] = args.generation_batch_size
    splits = pipeline.prepare_splits(defaults, args.output_root)
    alignment = experiment["alignment"]
    prompts = e3.prepare_alignment_prompts(
        splits, alignment["n_prompts"], defaults["seed"], args.output_root
    )
    print(f"Prompts: {splits.sizes()}; alignment prompts: {len(prompts):,}")

    for pair in experiment["pairs"]:
        if pair["target"] in args.targets:
            run_pair(
                pair["source"],
                pair["target"],
                experiment,
                defaults,
                splits,
                prompts,
                args.output_root,
                args.overwrite,
            )
            release_memory()  # the target model went out of scope when run_pair returned

    table = pipeline.write_summary_table(args.output_root / e3.EXPERIMENT)
    print(f"Summary: {table}")
    print(table.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
