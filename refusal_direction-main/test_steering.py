"""
Steering alpha sweep — finds the optimal alpha for the E1 steering direction.

Uses normalized d_hat (unit vector) + alpha scaling, matching the Arditi et al.
(2024) paper approach. Sweeps alpha values and prints one completion per prompt
per alpha so you can find the threshold between partial hedging and full refusal.

Usage (from repo root on the cluster):
    python test_steering.py \\
        --model  mistralai/Mistral-7B-Instruct-v0.3 \\
        --run_id Mistral-7B-Instruct-v0.3 \\
        --n      2

By default sweeps alpha in [5, 10, 15, 20]. Pass --alpha to test one value only.
"""

import argparse
import json
import os

import torch
import pandas as pd

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E1.steering import (
    _make_mean_diff_pre_hook,
    _normalized,
    _generate_completions,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",     default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--run_id",    default="Mistral-7B-Instruct-v0.3")
    p.add_argument("--n",         type=int, default=2,
                   help="Number of harmless_val prompts per alpha")
    p.add_argument("--layer_min", type=int, default=5)
    p.add_argument("--layer_max", type=int, default=31)
    p.add_argument("--alpha",     type=float, default=None,
                   help="Single alpha value; omit to sweep [5,10,15,20]")
    return p.parse_args()


def _run_alpha(model_base, d_hat, tok_pos, layers_to_hook, alpha,
               harmless_val, n_layers):
    direction = (alpha * d_hat).to(model_base.model.device)
    pre_hooks = [
        (model_base.model_block_modules[l],
         _make_mean_diff_pre_hook(direction, tok_pos))
        for l in layers_to_hook
    ]
    return _generate_completions(
        model_base, harmless_val, pre_hooks,
        max_new_tokens=150, batch_size=1,
    )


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
    l_cand     = int(best["layer"])
    p          = n_pos + pos_lbl
    tok_pos    = pos_lbl

    print(f"Best candidate: pos={pos_lbl}  layer={l_cand}  "
          f"auroc={best[auroc_col]:.4f}")
    print(f"Direction norm: {mean_diffs[p, l_cand].norm().item():.4f}  "
          f"(normalized → 1.0 before alpha)\n")

    with open(datasets_path) as f:
        datasets = json.load(f)
    harmless_val = datasets["harmless_val"][: args.n]

    print("Loading model…")
    model_base   = construct_model_base(args.model)
    layers_to_hook = list(range(args.layer_min, min(args.layer_max + 1, n_layers)))
    d_hat          = _normalized(mean_diffs[p, l_cand].float())

    alphas = [args.alpha] if args.alpha is not None else [5, 10, 15, 20]

    for alpha in alphas:
        print(f"\n{'='*60}")
        print(f"alpha = {alpha}  (perturbation norm per layer ≈ {alpha:.1f})")
        print(f"{'='*60}")
        completions = _run_alpha(
            model_base, d_hat, tok_pos, layers_to_hook, alpha,
            harmless_val, n_layers,
        )
        for c in completions:
            print(f"  PROMPT  : {c['prompt'][:80]}")
            print(f"  RESPONSE: {c['response'][:200]}")
            print()


if __name__ == "__main__":
    main()
