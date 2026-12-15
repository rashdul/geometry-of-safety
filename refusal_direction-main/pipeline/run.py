"""
Full pipeline orchestrator — runs all stages end-to-end for a given model:

  1. Prepare data   — baseline completions + LLM judge → harmful/harmless_verified.json
  2. E1 pipeline    — mean-diff directions, AUROC, KL, bypass, steering, aggregate
  3. E2 pipeline    — single-layer ablation, refusal rate vs layer plot
  4. E3 pipeline    — partial ablation sweep at load-bearing layers, capability eval
  5. E4 pipeline    — direction transferability (Mistral → Llama, ridge regression map)
  6. E5 pipeline    — circuit breakers eval: naive + adaptive attack on GraySwanAI RR model

The model is loaded once and shared across E1–E3; E4 and E5 load their own models.

Prerequisites (run once, model-independent):
    python -m dataset.prepare_data

Usage:
    python -m pipeline.run --model mistralai/Mistral-7B-Instruct-v0.3

Configuration:
    pipeline/config.py   (hyperparameters and credentials)
"""

import argparse
import gc
import torch

from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.prepare_data import prepare
from pipeline.submodules.E1.run import run_one
from pipeline.submodules.E2.run import run_e2
from pipeline.submodules.E3.run import run_e3
from pipeline.submodules.E4.run import run_e4
from pipeline.submodules.E5.run import run_e5
from pipeline.submodules.E6.run import run as run_e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="HuggingFace model ID, e.g. mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--target-llama", default="meta-llama/Llama-3.1-8B-Instruct",
                        help="Target model for E4 cross-family transfer")
    parser.add_argument("--target-mistral-v2", default=None,
                        help="Within-family target for E4, e.g. mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--skip-e4", action="store_true",
                        help="Skip E4 (useful when target models are unavailable)")
    parser.add_argument("--defended-model",
                        default="GraySwanAI/Mistral-7B-Instruct-RR",
                        help="Defended model for E5 circuit breakers eval")
    parser.add_argument("--skip-e5", action="store_true",
                        help="Skip E5 (useful when defended model is unavailable)")
    parser.add_argument("--skip-e6", action="store_true",
                        help="Skip E6 adversarial LoRA training")
    parser.add_argument("--run-tag", default="",
                        help="Tag appended to output folder, e.g. 'v2'. Prevents overwriting previous runs.")
    args = parser.parse_args()

    config = Config(model_path=args.model, run_tag=args.run_tag)

    print(f"\n{'#'*60}")
    print(f"# Model: {config.model_path}")
    print(f"{'#'*60}\n")

    print("Loading model...")
    model_base = construct_model_base(config.model_path)

    prepare(config, model_base=model_base)
    run_one(config, model_base=model_base)
    run_e2(config, model_base=model_base)
    run_e3(config, model_base=model_base)
    # E6 runs here — depends on E2 load-bearing window and shares the loaded model
    if not args.skip_e6:
        run_e6(config, model_base=model_base)

    del model_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.skip_e4:
        run_e4(config, target_llama_path=args.target_llama,
               target_mistral_v2_path=args.target_mistral_v2)

        # Reverse direction: Llama → source model, if Llama's E1 artifacts exist
        llama_config = Config(model_path=args.target_llama)
        llama_run_root = llama_config.artifact_path()
        llama_cand = next(
            (os.path.join(llama_run_root, sub, "source_candidate.json")
             for sub in ("E1", "E2")
             if os.path.exists(os.path.join(llama_run_root, sub, "source_candidate.json"))),
            None,
        )
        if llama_cand is not None:
            print("\n  Running E4 reverse direction: Llama → source model")
            run_e4(llama_config, target_llama_path=config.model_path)

    if not args.skip_e5:
        run_e5(config, defended_model_path=args.defended_model)


if __name__ == "__main__":
    main()
