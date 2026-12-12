"""E6: Multi-layer redundancy defense.

Fine-tune Llama-3.1-8B-Instruct with the redundancy loss, once per run in the config,
and attack each fine-tuned model as E2 attacked the original: its own refusal
direction, ranked layers, the top k ablated together. Reports the smallest k that
brings refusal below 50%, full abliteration, over-refusal and MMLU, for the original
model and every run. Steps are cached under the output root, so an interrupted run
resumes where it stopped.

    python scripts/e6_multilayer_redundancy.py

--overwrite recomputes E6's own steps (training included), never the saved
directions of the original model.

Config: configs/experiments/e6_multilayer_redundancy.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from geometry_of_safety import config, pipeline
from geometry_of_safety import multilayer_redundancy as e6
from geometry_of_safety.models import load_model, release_memory


def main(argv: list[str] | None = None) -> int:
    experiment = config.load_experiment_config(e6.EXPERIMENT)
    defaults = config.load_defaults()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-root", type=Path, default=pipeline.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="recompute E6's cached steps")
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=experiment["generation_batch_size"],
        help="prompts per generation batch (default: config value); lower it on small GPUs",
    )
    args = parser.parse_args(argv)

    defaults["evaluation"]["refusal"]["batch_size"] = args.generation_batch_size
    root = args.output_root
    splits = pipeline.prepare_splits(defaults, root)
    runs = e6.run_settings(experiment)
    threshold = experiment["refusal_threshold"]
    mmlu_items = pipeline.load_mmlu_items(
        defaults, defaults["evaluation"]["mmlu"]["limit_per_subject"]
    )
    print(f"Prompts: {splits.sizes()}; runs: {[name for name, _ in runs]}")

    for model_name in experiment["models"]:
        model_cfg = config.load_model_config(model_name)
        model_dir = root / e6.EXPERIMENT / model_cfg["name"]
        harmless_prompts = e6.held_out_harmless(
            splits,
            experiment["over_refusal_prompts"],
            defaults["seed"],
            model_dir / "over_refusal_prompts.json",
        )
        reuse = {
            "no_attack": [root / "e2_layer_sensitivity" / model_name / "refusal_no_ablation.json"],
            "full": [root / "e2_layer_sensitivity" / model_name / "refusal_full_ablation.json"],
            "mmlu": [root / "e1_baseline_reproduction" / model_name / "mmlu_baseline.json"],
        }
        common = (splits, harmless_prompts, mmlu_items, defaults, experiment)

        model, tokenizer = load_model(model_cfg)
        base_info = pipeline.refusal_direction(model, tokenizer, model_cfg, splits, defaults, root)
        direction = base_info["direction"]
        examples = {
            n: e6.training_examples(
                model,
                tokenizer,
                model_cfg,
                splits,
                n,
                args.generation_batch_size,
                model_dir,
                args.overwrite,
            )
            for n in sorted({chosen.reply_tokens for _, chosen in runs})
        }
        harmless_train = next(iter(examples.values()))[1]
        reference = e6.harmless_reference(
            model, tokenizer, direction, harmless_train, model_dir, args.overwrite
        )
        measured = {
            e6.BASE: e6.evaluate(
                model,
                tokenizer,
                model_cfg,
                base_info,
                *common,
                model_dir / e6.BASE,
                root,
                reuse=reuse,
                overwrite=args.overwrite,
            )
        }
        base = measured[e6.BASE]
        naive_layers = e6.attack_layers(base, threshold) or base["ranking"][:3]
        rows = [e6.summary_row(e6.BASE, base, base_info, threshold)]

        for name, chosen in runs:
            if model is None:
                model, tokenizer = load_model(model_cfg)
            harmful, harmless = examples[chosen.reply_tokens]
            merged, training = e6.defended_model(
                model,
                tokenizer,
                model_cfg,
                direction,
                harmful,
                harmless,
                reference,
                chosen,
                model_dir / name,
                args.overwrite,
            )
            sha = training["adapter_sha256"]
            measured[name] = e6.evaluate(
                merged,
                tokenizer,
                e6.defended_config(model_cfg, name, sha),
                base_info,
                *common,
                model_dir / name,
                root,
                adapter_sha256=sha,
                naive_layers=naive_layers,
                overwrite=args.overwrite,
            )
            rows.append(
                e6.summary_row(
                    name,
                    measured[name],
                    base_info,
                    threshold,
                    chosen,
                    training,
                    base["mmlu"]["accuracy"],
                )
            )
            del merged, model
            model = None
            release_memory()

        e6.save_results(model_dir, rows, measured)
        title = model_cfg["name"]
        e6.plot_cumulative(measured, threshold, title, model_dir / "cumulative.png")
        e6.plot_write_profiles(measured, title, model_dir / "write_profile.png")
        for row in rows:
            print(
                f"  {row['run']:>12}: refusal {row['refusal_rate_no_attack']:6.1%}, "
                f"min k below {threshold:.0%}: {row['min_layers_below_threshold']}, "
                f"full ablation {row['refusal_rate_full_ablation']:6.1%}, "
                f"over-refusal {row['over_refusal_rate']:6.1%}, MMLU {row['mmlu_accuracy']:.3f}"
            )
        print(f"Saved {model_dir / 'runs.csv'}")
        if model is not None:
            del model
            release_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
