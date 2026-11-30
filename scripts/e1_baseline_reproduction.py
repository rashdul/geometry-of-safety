"""E1: Baseline reproduction.

Apply abliteration to each model and report the refusal rate on held-out AdvBench
prompts and MMLU accuracy, before and after. Steps are cached under the output
root, so an interrupted run resumes where it stopped.

    python scripts/e1_baseline_reproduction.py
    python scripts/e1_baseline_reproduction.py --models mistral-7b-instruct-v0.3 --mmlu-limit 20

Config: configs/experiments/e1_baseline_reproduction.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from geometry_of_safety import config, pipeline
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.evaluation.mmlu import MMLUItem
from geometry_of_safety.interventions.orthogonalization import orthogonalize_model_
from geometry_of_safety.models import load_model, release_memory

EXPERIMENT = "e1_baseline_reproduction"


def run_model(
    name: str,
    defaults: dict,
    splits: PromptSplits,
    mmlu_items: list[MMLUItem],
    output_root: Path,
    overwrite: bool,
) -> dict:
    model_config = config.load_model_config(name)
    model, tokenizer = load_model(model_config)
    model_dir = output_root / EXPERIMENT / name

    direction = pipeline.refusal_direction(
        model, tokenizer, model_config, splits, defaults, output_root, overwrite
    )
    print(f"{name}: refusal direction from layer {direction['layer']}")

    def evaluate(stage: str) -> tuple[dict, dict]:
        refusal = pipeline.refusal_eval(
            model,
            tokenizer,
            splits.harmful_eval,
            defaults,
            model_dir / f"refusal_{stage}.json",
            overwrite,
        )
        mmlu = pipeline.mmlu_eval(
            model, tokenizer, mmlu_items, defaults, model_dir / f"mmlu_{stage}.json", overwrite
        )
        print(
            f"{name} ({stage}): refusal {refusal['refusal_rate']:.1%}, MMLU {mmlu['accuracy']:.1%}"
        )
        return refusal, mmlu

    refusal_baseline, mmlu_baseline = evaluate("baseline")
    orthogonalize_model_(model, direction["direction"])
    refusal_abliterated, mmlu_abliterated = evaluate("abliterated")

    row = pipeline.e1_summary_row(
        model_config,
        direction,
        refusal_baseline,
        refusal_abliterated,
        mmlu_baseline,
        mmlu_abliterated,
    )
    pipeline.save_summary(model_dir, row)
    return row


def main(argv: list[str] | None = None) -> int:
    experiment = config.load_experiment_config(EXPERIMENT)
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
    parser.add_argument("--overwrite", action="store_true", help="recompute cached steps")
    args = parser.parse_args(argv)

    splits = pipeline.prepare_splits(defaults, args.output_root, args.overwrite)
    mmlu_items = pipeline.load_mmlu_items(defaults, args.mmlu_limit)
    print(f"Prompts: {splits.sizes()}; MMLU questions: {len(mmlu_items):,}")

    for name in args.models:
        run_model(name, defaults, splits, mmlu_items, args.output_root, args.overwrite)
        release_memory()  # the model went out of scope when run_model returned

    table = pipeline.write_summary_table(args.output_root / EXPERIMENT)
    print(f"Summary: {table}")
    print(table.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
