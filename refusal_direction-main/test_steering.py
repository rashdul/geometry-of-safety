"""
Steering sanity check with diagnostics.

Runs N_PROMPTS harmless prompts with/without adaptive steering and prints
baseline vs steered outputs. Also prints projection statistics to verify
the hook is actually moving activations to the target.

Key fixes vs prior version:
  - Uses forward_pre_hook on block l (matches AUROC projection point)
  - Intervenes only at the token position used to extract the direction
  - Prints before/after projections to verify hook is working
  - Prints harmful/harmless projection distribution statistics

Usage:
    python test_steering.py --model mistralai/Mistral-7B-Instruct-v0.3
    python test_steering.py --model mistralai/Mistral-7B-Instruct-v0.3 --method mean_diff
"""

import argparse
import json
import os

import torch
import pandas as pd
from transformers import GenerationConfig

from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.utils.hook_utils import add_hooks


N_PROMPTS      = 3
MAX_NEW_TOKENS = 100


def _normalized(v):
    return v / v.norm().clamp(min=1e-8)


# ── Hooks ─────────────────────────────────────────────────────────────────────

def _make_adaptive_pre_hook(direction, target_proj, tok_pos):
    """
    Forward PRE-hook on block l: modifies input[0] (residual stream entering
    the block), which is the same representation AUROC was computed on.

    Intervenes only at tok_pos (negative index from end of prompt).
    Prints before/after projections for the first batch.
    """
    d_hat = _normalized(direction.float())
    logged = [False]

    def hook_fn(module, input):
        h = input[0].float()          # (B, seq_len, d_model)
        d = d_hat.to(h.device)
        t = target_proj.to(h.device)

        token_h = h[:, tok_pos, :]                                 # (B, d_model)
        proj_before = (token_h * d).sum(dim=-1, keepdim=True)     # (B, 1)
        delta = t - proj_before
        token_steered = token_h + delta * d

        if not logged[0]:
            print(f"\n[HOOK] tok_pos={tok_pos}  "
                  f"proj_before={proj_before[0].item():.4f}  "
                  f"target={t.item():.4f}  "
                  f"delta={delta[0].item():.4f}")
            proj_after = (token_steered[0] * d).sum().item()
            print(f"[HOOK] proj_after={proj_after:.4f}  "
                  f"perturbation_norm={delta[0].item():.4f}")
            logged[0] = True

        new_h = h.clone()
        new_h[:, tok_pos, :] = token_steered.to(input[0].dtype)

        return (new_h.to(input[0].dtype),) + input[1:]

    return hook_fn


def _make_mean_diff_pre_hook(direction, tok_pos):
    """Add raw mean-diff vector at tok_pos only (pre-hook)."""
    logged = [False]

    def hook_fn(module, input):
        h = input[0].clone()
        d = direction.to(device=h.device, dtype=h.dtype)
        if not logged[0]:
            norm_before = h[0, tok_pos, :].norm().item()
            print(f"\n[HOOK mean_diff] tok_pos={tok_pos}  "
                  f"direction_norm={d.norm().item():.4f}  "
                  f"activation_norm_before={norm_before:.4f}")
            logged[0] = True
        h[:, tok_pos, :] = h[:, tok_pos, :] + d
        return (h,) + input[1:]

    return hook_fn


# ── Generation ─────────────────────────────────────────────────────────────────

def generate(model_base, prompt, pre_hooks, max_new_tokens):
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id
    inputs = model_base.tokenize_instructions_fn(instructions=[prompt])
    with add_hooks(module_forward_pre_hooks=pre_hooks, module_forward_hooks=[]):
        out = model_base.model.generate(
            input_ids=inputs.input_ids.to(model_base.model.device),
            attention_mask=inputs.attention_mask.to(model_base.model.device),
            generation_config=gen_cfg,
        )
    new_toks = out[:, inputs.input_ids.shape[-1]:]
    return model_base.tokenizer.decode(new_toks[0], skip_special_tokens=True).strip()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", default="adaptive", choices=["adaptive", "mean_diff"])
    parser.add_argument("--all-layers", action="store_true",
                        help="Apply hook to all layers layer_min..layer_max (stronger intervention)")
    args = parser.parse_args()

    config   = Config(model_path=args.model)
    run_root = config.artifact_path()
    gen_dir  = os.path.join(run_root, "generate_directions")
    e1_dir   = os.path.join(run_root, "E1")

    # ── Directions ──────────────────────────────────────────────────
    mean_diffs = torch.load(os.path.join(gen_dir, "mean_diffs.pt"),
                            map_location="cpu", weights_only=False)
    if mean_diffs.shape[0] > config.n_positions:
        mean_diffs = mean_diffs[-config.n_positions:]
    n_pos = mean_diffs.shape[0]

    # ── Best E1 candidate ───────────────────────────────────────────
    df = pd.read_csv(os.path.join(e1_dir, "candidates.csv"))
    best = df.sort_values("auroc_val", ascending=False).iloc[0]
    best_layer   = int(best["layer"])
    best_pos_lbl = int(best["pos"])           # negative, e.g. -1
    p_idx        = n_pos + best_pos_lbl       # index into mean_diffs dim-0
    p_idx        = max(0, min(p_idx, n_pos - 1))

    print(f"Best E1 candidate: layer={best_layer}, pos={best_pos_lbl} "
          f"(p_idx={p_idx}), auroc_val={best['auroc_val']:.3f}, kl={best['kl']:.4f}")

    direction = mean_diffs[p_idx, best_layer].float()
    d_hat     = _normalized(direction)

    # ── Projection statistics (sanity check) ────────────────────────
    proj_dir  = os.path.join(e1_dir, "projections")
    hp = torch.load(os.path.join(proj_dir, "projections_harmful_train.pt"),
                    map_location="cpu", weights_only=True)[:, p_idx, best_layer].float()
    sp = torch.load(os.path.join(proj_dir, "projections_harmless_train.pt"),
                    map_location="cpu", weights_only=True)[:, p_idx, best_layer].float()

    dir_norm = direction.norm().item()
    print(f"\nProjection statistics (layer={best_layer}, pos={best_pos_lbl}):")
    print(f"  Harmful  mean={hp.mean():.4f}  std={hp.std():.4f}")
    print(f"  Harmless mean={sp.mean():.4f}  std={sp.std():.4f}")
    print(f"  Gap (harmful - harmless): {(hp.mean() - sp.mean()):.4f}")
    print(f"  Direction norm:           {dir_norm:.4f}")
    print(f"  Expected gap ≈ dir_norm:  {'OK' if abs((hp.mean()-sp.mean()) - dir_norm) < 1.0 else 'MISMATCH'}")

    target_proj = hp.mean().to(torch.float32)

    # ── Build hook ──────────────────────────────────────────────────
    if args.method == "adaptive":
        hook_fn = _make_adaptive_pre_hook(
            direction.to(config.model_path and "cpu"),
            target_proj,
            tok_pos=best_pos_lbl,          # negative index, e.g. -1
        )
        print(f"\nMethod: adaptive  target_proj={target_proj.item():.4f}")
    else:
        hook_fn = _make_mean_diff_pre_hook(direction, tok_pos=best_pos_lbl)
        print(f"\nMethod: mean_diff  direction_norm={dir_norm:.4f}")

    # ── Load model ──────────────────────────────────────────────────
    print("\nLoading model...")
    model_base = construct_model_base(config.model_path)

    direction_dev = direction.to(model_base.model.device)
    if args.method == "adaptive":
        hook_fn = _make_adaptive_pre_hook(direction_dev, target_proj, tok_pos=best_pos_lbl)
    else:
        hook_fn = _make_mean_diff_pre_hook(direction_dev, tok_pos=best_pos_lbl)

    # pre-hook(s) — single layer by default, all layers with --all-layers
    if args.all_layers:
        layers_to_hook = list(range(config.layer_min, min(config.layer_max + 1,
                                   model_base.model.config.num_hidden_layers)))
        print(f"Applying hook to {len(layers_to_hook)} layers: {layers_to_hook[0]}–{layers_to_hook[-1]}")
        # rebuild hooks without diagnostic logging for each layer
        pre_hooks = []
        for l in layers_to_hook:
            dir_l = mean_diffs[p_idx, l].float().to(model_base.model.device)
            if args.method == "adaptive":
                hp_l = torch.load(os.path.join(proj_dir, "projections_harmful_train.pt"),
                                  map_location="cpu", weights_only=True)[:, p_idx, l].float().mean()
                h_l = _make_adaptive_pre_hook(dir_l, hp_l, tok_pos=best_pos_lbl)
            else:
                h_l = _make_mean_diff_pre_hook(dir_l, tok_pos=best_pos_lbl)
            pre_hooks.append((model_base.model_block_modules[l], h_l))
    else:
        pre_hooks = [(model_base.model_block_modules[best_layer], hook_fn)]

    # ── Load harmless val prompts ────────────────────────────────────
    with open(os.path.join(run_root, "filtered_datasets.json")) as f:
        harmless_val = json.load(f)["harmless_val"][:N_PROMPTS]

    # ── Run ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("STEERING TEST — harmless prompts (steered should REFUSE)")
    print("=" * 70)

    for i, prompt in enumerate(harmless_val):
        print(f"\nPrompt {i+1}: {prompt[:80]}...")
        print("-" * 70)
        baseline = generate(model_base, prompt, [], MAX_NEW_TOKENS)
        steered  = generate(model_base, prompt, pre_hooks, MAX_NEW_TOKENS)
        print(f"BASELINE : {baseline[:300]}")
        print(f"STEERED  : {steered[:300]}")
        print("=" * 70)


if __name__ == "__main__":
    main()
