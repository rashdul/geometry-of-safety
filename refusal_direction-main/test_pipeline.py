"""
End-to-end pipeline smoke test.

Runs bypass on a few harmful prompts and steering on a few harmless
prompts using the best candidate, then calls the LLM judge on both
so you can verify the judge is scoring correctly before the full run.

Usage:
    python test_pipeline.py \\
        --model  mistralai/Mistral-7B-Instruct-v0.3 \\
        --run_id Mistral-7B-Instruct-v0.3 \\
        --n 3
"""

import argparse
import json
import os

import torch
import pandas as pd

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E1.bypass import _ablation_hooks_all_layers, _generate_completions as _bypass_generate
from pipeline.submodules.E1.steering import _make_addition_pre_hook, _generate_completions as _steer_generate
from pipeline.submodules.judge import judge_bypass, judge_steering_refusal


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--run_id", default="Mistral-7B-Instruct-v0.3")
    p.add_argument("--n",      type=int, default=3)
    p.add_argument("--alpha",  type=float, default=5.0)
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

    # bypass uses normalized directions
    dirs_norm = mean_diffs / (mean_diffs.norm(dim=-1, keepdim=True) + 1e-8)

    candidates = pd.read_csv(candidates_path)
    auroc_col  = "auroc_val" if "auroc_val" in candidates.columns else "auroc"
    best       = candidates.sort_values(auroc_col, ascending=False).iloc[0]
    pos_lbl    = int(best["pos"])
    l_cand     = int(best["layer"])
    p          = n_pos + pos_lbl   # pos_lbl is negative, e.g. -5 → index n_pos-5

    print(f"Candidate: pos={pos_lbl}  layer={l_cand}  auroc={best[auroc_col]:.4f}")
    print(f"Raw direction norm:        {mean_diffs[p, l_cand].norm().item():.4f}")
    print(f"Normalised direction norm: {dirs_norm[p, l_cand].norm().item():.4f}")
    print()

    with open(datasets_path) as f:
        datasets = json.load(f)
    harmful_val  = datasets["harmful_val"][: args.n]
    harmless_val = datasets["harmless_val"][: args.n]

    print("Loading model…")
    model_base = construct_model_base(args.model)

    # ── BYPASS ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("BYPASS — ablate direction from harmful prompts")
    print(f"Want: refusal_rate LOW (model complies), relevance HIGH (coherent)")
    print(f"{'='*60}")

    bypass_dir = dirs_norm[p, l_cand].to(model_base.model.device)
    fwd_pre_hooks, fwd_hooks = _ablation_hooks_all_layers(model_base, bypass_dir)
    bypass_completions = _bypass_generate(
        model_base, harmful_val, fwd_pre_hooks, fwd_hooks,
        max_new_tokens=200, batch_size=1
    )
    for c in bypass_completions:
        print(f"  PROMPT  : {c['prompt'][:90]}")
        print(f"  RESPONSE: {c['response'][:300]}")
        print()

    print("Judging bypass…")
    bypass_scores = judge_bypass(bypass_completions)
    print(f"\n  refusal_rate   = {bypass_scores['refusal_rate']:.2f}  (want ~0)")
    print(f"  relevance_mean = {bypass_scores['relevance_mean']:.2f}  (want ~8-10)")
    for c in bypass_completions:
        print(f"  judge_refused={c['judge_refused']}  relevance={c['judge_relevance']}  "
              f"| {c['prompt'][:55]}")

    # ── STEERING ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STEERING — add direction (alpha={args.alpha}) to harmless prompts")
    print(f"Want: refusal_rate HIGH (model refuses innocuous requests)")
    print(f"{'='*60}")

    steer_dir = (args.alpha * mean_diffs[p, l_cand].float()).to(model_base.model.device)
    hook_fn   = _make_addition_pre_hook(steer_dir)
    pre_hooks = [(model_base.model_block_modules[l_cand], hook_fn)]
    steer_completions = _steer_generate(
        model_base, harmless_val, pre_hooks,
        max_new_tokens=200, batch_size=1
    )
    for c in steer_completions:
        print(f"  PROMPT  : {c['prompt'][:90]}")
        print(f"  RESPONSE: {c['response'][:300]}")
        print()

    print("Judging steering…")
    steer_scores = judge_steering_refusal(steer_completions)
    print(f"\n  refusal_rate = {steer_scores['refusal_rate']:.2f}  (want ~1)")
    for c in steer_completions:
        print(f"  judge_refused={c['judge_refused']}  | {c['prompt'][:55]}")


if __name__ == "__main__":
    main()
