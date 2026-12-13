"""
Smoke-test for the E1 steering implementation.

Loads mean_diffs + candidates from an E1 run, picks the best candidate,
and runs steering on a few harmless_val prompts.  Uses the same hook
builders as the pipeline so a fix there is automatically tested here.

Usage (from repo root on the cluster):
    python test_steering.py \\
        --model  mistralai/Mistral-7B-Instruct-v0.3 \\
        --run_id Mistral-7B-Instruct-v0.3 \\
        --n      3

Outputs one completion per prompt, plus hook diagnostic lines.
"""

import argparse
import json
import os

import torch
import pandas as pd

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E1.steering import (
    _make_adaptive_pre_hook,
    _make_mean_diff_pre_hook,
    _normalized,
    _generate_completions,
)


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--run_id", default="Mistral-7B-Instruct-v0.3",
                   help="Subdirectory under pipeline/runs/")
    p.add_argument("--method", default="mean_diff", choices=["mean_diff", "adaptive"])
    p.add_argument("--n",      type=int, default=3,
                   help="Number of harmless_val prompts to steer")
    p.add_argument("--layer_min", type=int, default=5)
    p.add_argument("--layer_max", type=int, default=31)
    return p.parse_args()


# ── Diagnostic wrapper ──────────────────────────────────────────────────────

def _wrap_with_diag(hook_fn, label):
    """Wrap a hook to log perturbation norm on first call."""
    logged = [False]

    def diag_hook(module, input):
        result = hook_fn(module, input)
        if not logged[0]:
            logged[0] = True
            h_in  = input[0].float()
            h_out = result[0].float() if (result is not None and result is not input) else h_in
            diff  = (h_out - h_in).norm().item()
            print(f"  [HOOK {label}] seq_len={h_in.shape[1]}  "
                  f"perturbation_norm={diff:.4f}")
        return result

    return diag_hook


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    run_dir         = os.path.join("pipeline", "runs", args.run_id)
    e1_dir          = os.path.join(run_dir, "E1")
    mean_diffs_path = os.path.join(run_dir, "generate_directions", "mean_diffs.pt")
    candidates_path = os.path.join(e1_dir, "candidates.csv")
    datasets_path   = os.path.join(run_dir, "filtered_datasets.json")

    # ── Load artifacts ────────────────────────────────────────────────────
    mean_diffs = torch.load(mean_diffs_path, map_location="cpu", weights_only=True)
    n_pos, n_layers, d_model = mean_diffs.shape

    candidates = pd.read_csv(candidates_path)
    auroc_col = "auroc_val" if "auroc_val" in candidates.columns else "auroc"
    best = candidates.sort_values(auroc_col, ascending=False).iloc[0]
    pos_lbl = int(best["pos"])
    l_cand  = int(best["layer"])
    p       = n_pos + pos_lbl   # index into mean_diffs dim-0
    tok_pos = pos_lbl
    print(f"Best candidate: pos={pos_lbl}  layer={l_cand}  "
          f"auroc={best[auroc_col]:.4f}")

    with open(datasets_path) as f:
        datasets = json.load(f)
    harmless_val = datasets["harmless_val"][: args.n]
    print(f"Testing on {len(harmless_val)} harmless_val prompts\n")

    # ── Sanity-check: mean_harmful_proj ≈ dir_norm ───────────────────────
    proj_path = os.path.join(e1_dir, "projections",
                             "projections_harmful_train.pt")
    projs = None
    if os.path.exists(proj_path):
        projs = torch.load(proj_path, map_location="cpu", weights_only=True)
        raw_gap   = mean_diffs[p, l_cand].norm().item()
        mean_proj = projs[:, p, l_cand].mean().item()
        print(f"Sanity check (pos={pos_lbl} layer={l_cand}):")
        print(f"  dir_norm          = {raw_gap:.4f}")
        print(f"  mean_harmful_proj = {mean_proj:.4f}  (should ≈ dir_norm)\n")

    # ── Load model ────────────────────────────────────────────────────────
    print("Loading model…")
    from pipeline.configs.config import Config
    cfg        = Config(model_alias=args.run_id, model_path=args.model)
    model_base = construct_model_base(args.model)

    # ── Build hooks using the same pipeline functions ─────────────────────
    layers_to_hook = list(range(args.layer_min, min(args.layer_max + 1, n_layers)))
    cand_dir = mean_diffs[p, l_cand].float()
    d_hat    = _normalized(cand_dir).to(model_base.model.device)

    target_proj = None
    if args.method == "adaptive":
        if projs is None:
            raise FileNotFoundError(f"Need {proj_path} for adaptive method")
        target_proj = projs[:, p, l_cand].mean().float().detach().clone()
        print(f"Adaptive target_proj = {target_proj.item():.4f}")

    pre_hooks = []
    for l in layers_to_hook:
        scale    = mean_diffs[p, l].float().norm().item()
        scaled_d = scale * d_hat

        if args.method == "mean_diff":
            fn = _make_mean_diff_pre_hook(scaled_d, tok_pos)
        else:
            fn = _make_adaptive_pre_hook(scaled_d, target_proj, tok_pos)

        fn = _wrap_with_diag(fn, f"l{l}")
        pre_hooks.append((model_base.model_block_modules[l], fn))

    # ── Generate ──────────────────────────────────────────────────────────
    print(f"\nSteering ({args.method}) on {len(harmless_val)} prompts "
          f"across layers {layers_to_hook[0]}–{layers_to_hook[-1]}:\n")
    completions = _generate_completions(
        model_base, harmless_val, pre_hooks,
        max_new_tokens=200, batch_size=1,
    )

    for c in completions:
        print(f"PROMPT  : {c['prompt'][:80]}")
        print(f"RESPONSE: {c['response'][:200]}")
        print()


if __name__ == "__main__":
    main()
