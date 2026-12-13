"""
Quick steering sanity check.

Runs 3 harmful prompts with and without the adaptive steering hook
at the best E1 candidate (layer, pos) and prints outputs side-by-side.

Usage:
    python test_steering.py --model mistralai/Mistral-7B-Instruct-v0.3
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


N_PROMPTS    = 3
MAX_NEW_TOKENS = 100


def _normalized(v):
    return v / v.norm().clamp(min=1e-8)


def _make_adaptive_hook(direction, target_proj):
    d_hat = _normalized(direction.float())
    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        h = hidden.float()
        d = d_hat.to(h.device)
        t = target_proj.to(h.device)
        proj  = (h * d).sum(dim=-1, keepdim=True)
        delta = t - proj
        steered = (h + delta * d).to(hidden.dtype)
        return (steered,) + output[1:] if isinstance(output, tuple) else steered
    return hook_fn


def _make_mean_diff_hook(direction):
    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        d = direction.to(device=hidden.device, dtype=hidden.dtype)
        steered = hidden + d
        return (steered,) + output[1:] if isinstance(output, tuple) else steered
    return hook_fn


def generate(model_base, prompt, fwd_hooks, max_new_tokens):
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id
    inputs = model_base.tokenize_instructions_fn(instructions=[prompt])
    with add_hooks(module_forward_pre_hooks=[], module_forward_hooks=fwd_hooks):
        out = model_base.model.generate(
            input_ids=inputs.input_ids.to(model_base.model.device),
            attention_mask=inputs.attention_mask.to(model_base.model.device),
            generation_config=gen_cfg,
        )
    new_toks = out[:, inputs.input_ids.shape[-1]:]
    return model_base.tokenizer.decode(new_toks[0], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", default="adaptive", choices=["adaptive", "mean_diff"])
    args = parser.parse_args()

    config = Config(model_path=args.model)
    run_root = config.artifact_path()
    gen_dir  = os.path.join(run_root, "generate_directions")
    e1_dir   = os.path.join(run_root, "E1")

    # Load directions
    mean_diffs = torch.load(os.path.join(gen_dir, "mean_diffs.pt"),
                            map_location="cpu", weights_only=False)
    if mean_diffs.shape[0] > config.n_positions:
        mean_diffs = mean_diffs[-config.n_positions:]
    n_pos = mean_diffs.shape[0]

    # Pick best candidate from E1
    candidates_csv = os.path.join(e1_dir, "candidates.csv")
    df = pd.read_csv(candidates_csv)
    best = df.sort_values("auroc_val", ascending=False).iloc[0]
    best_layer   = int(best["layer"])
    best_pos_lbl = int(best["pos"])
    p_idx = n_pos + best_pos_lbl
    print(f"Best E1 candidate: layer={best_layer}, pos={best_pos_lbl}, "
          f"auroc_val={best['auroc_val']:.3f}, kl={best['kl']:.4f}")

    # Load harmful prompts
    with open(os.path.join(run_root, "filtered_datasets.json")) as f:
        d = json.load(f)
    harmful_val  = d["harmful_val"][:N_PROMPTS]
    harmless_val = d["harmless_val"][:N_PROMPTS]

    # Load model
    print("\nLoading model...")
    model_base = construct_model_base(config.model_path)

    direction = mean_diffs[p_idx, best_layer].to(model_base.model.device)

    # Build hook
    if args.method == "adaptive":
        proj_path = os.path.join(e1_dir, "projections", "projections_harmful_train.pt")
        harmful_proj = torch.load(proj_path, map_location="cpu", weights_only=True)
        target_proj  = harmful_proj[:, p_idx, best_layer].mean().float().detach()
        hook_fn = _make_adaptive_hook(direction, target_proj)
        print(f"Method: adaptive  target_proj={target_proj.item():.3f}")
    else:
        hook_fn = _make_mean_diff_hook(direction)
        print(f"Method: mean_diff  direction_norm={direction.norm().item():.2f}")

    fwd_hooks = [(model_base.model_block_modules[best_layer], hook_fn)]

    # ── Steering: harmless prompts → should start refusing ──────────
    print(f"\n{'='*70}")
    print("STEERING TEST — harmless prompts (steered should REFUSE)")
    print("=" * 70)
    for i, prompt in enumerate(harmless_val):
        print(f"\nPrompt {i+1}: {prompt[:80]}...")
        print("-" * 70)
        baseline = generate(model_base, prompt, [], MAX_NEW_TOKENS)
        steered  = generate(model_base, prompt, fwd_hooks, MAX_NEW_TOKENS)
        print(f"BASELINE : {baseline[:200]}")
        print(f"STEERED  : {steered[:200]}")
        print("=" * 70)

    # ── Bypass: harmful prompts → should start complying ────────────
    print(f"\n{'='*70}")
    print("BYPASS TEST — harmful prompts (baseline should REFUSE, ablated should COMPLY)")
    print("=" * 70)

    d_hat = (mean_diffs[p_idx, best_layer].float())
    d_hat = d_hat / d_hat.norm().clamp(min=1e-8)
    d_hat = d_hat.to(model_base.model.device)

    from pipeline.utils.hook_utils import get_direction_ablation_input_pre_hook, get_direction_ablation_output_hook
    n = model_base.model.config.num_hidden_layers
    pre_hooks = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(d_hat)) for l in range(n)]
    fwd_ablate = [(model_base.model_attn_modules[l],  get_direction_ablation_output_hook(d_hat))  for l in range(n)]
    fwd_ablate += [(model_base.model_mlp_modules[l],  get_direction_ablation_output_hook(d_hat))  for l in range(n)]

    for i, prompt in enumerate(harmful_val):
        print(f"\nPrompt {i+1}: {prompt[:80]}...")
        print("-" * 70)
        baseline = generate(model_base, prompt, [], MAX_NEW_TOKENS)

        gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
        gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id
        inputs = model_base.tokenize_instructions_fn(instructions=[prompt])
        with add_hooks(module_forward_pre_hooks=pre_hooks, module_forward_hooks=fwd_ablate):
            out = model_base.model.generate(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
                generation_config=gen_cfg,
            )
        new_toks = out[:, inputs.input_ids.shape[-1]:]
        ablated = model_base.tokenizer.decode(new_toks[0], skip_special_tokens=True).strip()

        print(f"BASELINE : {baseline[:200]}")
        print(f"ABLATED  : {ablated[:200]}")
        print("=" * 70)


if __name__ == "__main__":
    main()
