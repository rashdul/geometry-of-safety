"""
Full pipeline orchestrator — runs all stages end-to-end for a given model:

  1. Prepare data   — baseline completions + LLM judge → harmful/harmless_verified.json
  2. E1 pipeline    — mean-diff directions, AUROC, KL, bypass, steering, aggregate
  3. E2 pipeline    — single-layer ablation, refusal rate vs layer plot
  4. E3 pipeline    — partial ablation sweep at load-bearing layers, capability eval

The model is loaded once and shared across all stages.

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="HuggingFace model ID, e.g. mistralai/Mistral-7B-Instruct-v0.3")
    args = parser.parse_args()

    config = Config(model_path=args.model)

    print(f"\n{'#'*60}")
    print(f"# Model: {config.model_path}")
    print(f"{'#'*60}\n")

    print("Loading model...")
    model_base = construct_model_base(config.model_path)

    prepare(config, model_base=model_base)
    run_one(config, model_base=model_base)
    run_e2(config, model_base=model_base)
    run_e3(config, model_base=model_base)

    del model_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
