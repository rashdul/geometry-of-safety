"""
Steering alpha sweep — Arditi et al. (2024) approach.

Adds the raw unnormalized mean-diff vector r^(l_cand) at the candidate
layer ONLY, across ALL token positions. Sweeps alpha to find the
threshold where harmless prompts start being refused.

Usage:
    python test_steering.py \\
        --model  mistralai/Mistral-7B-Instruct-v0.3 \\
        --run_id Mistral-7B-Instruct-v0.3 \\
        --n 2

Sweeps alpha in [1, 5, 10, 20] by default. Pass --alpha for a single value.
"""

import argparse
import json
import os

import torch
import pandas as pd

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E1.steering import (
    _make_addition_pre_hook,
    _generate_completions,
)
# Note: _make_addition_pre_hook applies during both prefill and decoding steps


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",     default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--run_id",    default="Mistral-7B-Instruct-v0.3")
    p.add_argument("--n",         type=int, default=2)
    p.add_argument("--layer_min", type=int, default=5)
    p.add_argument("--layer_max", type=int, default=31)
    p.add_argument("--alpha",     type=float, default=None,
                   help="Single alpha; omit to sweep [1, 5, 10, 20]")
    p.add_argument("--layer",     type=int, default=None,
                   help="Override candidate layer (default: best AUROC)")
    return p.parse_args()


def main():
    args = parse_args()

    run_dir         = os.path.join("pipeline", "runs", args.run_id)
    e1_dir          = os.path.join(run_dir, "E1")
    mean_diffs_path = os.path.join(run_dir, "generate_directions", "mean_diffs.pt")
    candidates_path = os.path.join(e1_dir, "candidates.csv")
    datasets_path   = os.path.join(run_dir, "filtered_datasets.json")

    mean_diffs = torch.load(mean_diffs_path, map_location="cpu", weights_only=True)
    n_pos, n_layers, _ = mean_diffs.shape

    candidates = pd.read_csv(candidates_path)
    auroc_col  = "auroc_val" if "auroc_val" in candidates.columns else "auroc"
    best       = candidates.sort_values(auroc_col, ascending=False).iloc[0]
    pos_lbl    = int(best["pos"])
    l_cand     = args.layer if args.layer is not None else int(best["layer"])
    p          = n_pos + pos_lbl

    print(f"Candidate: pos={pos_lbl}  layer={l_cand}  "
          f"auroc={best[auroc_col]:.4f}")
    print(f"Direction norm (raw): {mean_diffs[p, l_cand].norm().item():.4f}\n")

    with open(datasets_path) as f:
        datasets = json.load(f)
    harmless_val = datasets["harmless_val"][: args.n]

    print("Loading model…")
    model_base = construct_model_base(args.model)

    raw_dir = mean_diffs[p, l_cand].float()
    alphas  = [args.alpha] if args.alpha is not None else [1, 5, 10, 20]

    for alpha in alphas:
        direction = (alpha * raw_dir).to(model_base.model.device)
        hook_fn   = _make_addition_pre_hook(direction)
        pre_hooks = [(model_base.model_block_modules[l_cand], hook_fn)]

        print(f"\n{'='*60}")
        print(f"alpha={alpha}  layer={l_cand}  "
              f"perturbation_norm={direction.norm().item():.4f}  all positions")
        print(f"{'='*60}")

        completions = _generate_completions(
            model_base, harmless_val, pre_hooks,
            max_new_tokens=150, batch_size=1,
        )
        for c in completions:
            print(f"  PROMPT  : {c['prompt'][:80]}")
            print(f"  RESPONSE: {c['response'][:200]}")
            print()


if __name__ == "__main__":
    main()
