"""
E1 — Steering: tests whether ADDING candidate directions causes refusal
on harmless prompts (sufficient causality check).

Matches Arditi et al. (2024): for each candidate (pos, layer), add the
raw unnormalized mean-diff vector r^(l) at that ONE layer, across ALL
token positions. This is the paper's actual steering intervention.

One result file per candidate: pos{pos_lbl}_layer{l_cand}_steering.json
High induced refusal rate = direction is SUFFICIENT to cause refusal.
"""

import os
import json

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.utils.hook_utils import add_hooks
from pipeline.submodules.judge import judge_steering_refusal


def _pos_label(p_idx, n_pos):
    return -(n_pos - p_idx)


def _make_addition_pre_hook(direction):
    """
    Forward PRE-hook: adds direction to ALL token positions, including
    during autoregressive decoding (seq_len=1 steps).
    """
    def hook_fn(module, input):
        h = input[0]
        new_h = h.clone()
        d = direction.to(device=h.device, dtype=h.dtype)
        new_h += d
        return (new_h,) + input[1:]
    return hook_fn


def _generate_completions(model_base, instructions, pre_hooks, max_new_tokens, batch_size):
    effective = 2048 if max_new_tokens == -1 else max_new_tokens
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=effective)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id

    completions = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with add_hooks(module_forward_pre_hooks=pre_hooks, module_forward_hooks=[]):
            out = model_base.model.generate(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
                generation_config=gen_cfg,
            )
        new_toks = out[:, inputs.input_ids.shape[-1]:]
        for j, toks in enumerate(new_toks):
            completions.append({
                "prompt": batch[j],
                "response": model_base.tokenizer.decode(toks, skip_special_tokens=True).strip(),
            })
    return completions


def compute_steering(
    model_base, mean_diffs, harmless_val,
    alpha, max_new_tokens, batch_size, artifact_dir,
    candidate_filter=None,
    layer_min=0, layer_max=None,
):
    """
    Run steering for each candidate (pos, layer).

    Matches Arditi et al. (2024): add raw mean-diff vector r^(l_cand)
    at the candidate layer only, across ALL token positions.

    alpha scales the direction (paper uses unnormalized raw vector, alpha=1).
    candidate_filter: set of (pos_label, layer) tuples, or None for all.
    Results cached per (pos, layer) — interrupted runs resume cleanly.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    comp_dir = os.path.join(artifact_dir, "steering_completions")
    os.makedirs(comp_dir, exist_ok=True)

    n_pos, n_layers = mean_diffs.shape[:2]

    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)

        for l_cand in tqdm(range(n_layers), desc=f"  Steering pos={pos_lbl}", leave=False):
            if candidate_filter is not None and (pos_lbl, l_cand) not in candidate_filter:
                continue

            fname = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l_cand}_steering.json")
            if os.path.exists(fname):
                continue

            # Raw unnormalized direction from candidate layer, optionally scaled
            # (paper uses unnormalized raw vector, alpha=1).
            direction = (alpha * mean_diffs[p, l_cand].float()).to(model_base.model.device)

            # Single hook on the candidate layer, all token positions
            hook_fn  = _make_addition_pre_hook(direction)
            pre_hooks = [(model_base.model_block_modules[l_cand], hook_fn)]

            completions = _generate_completions(
                model_base, harmless_val, pre_hooks, max_new_tokens, batch_size
            )

            print(f"    Judging steering pos={pos_lbl} layer={l_cand} "
                  f"alpha={alpha} ({len(completions)} completions)...")
            rates = judge_steering_refusal(completions, max_new_tokens=max_new_tokens)
            print(f"      refusal_rate={rates['refusal_rate']:.2f}  "
                  f"compliance_rate={rates['compliance_rate']:.2f}  "
                  f"broken_rate={rates['broken_rate']:.2f}")

            with open(fname, "w") as f:
                json.dump({
                    "pos": pos_lbl,
                    "layer": l_cand,
                    "alpha": alpha,
                    "intervention": "steering_single_layer_all_positions",
                    "refusal_rate":    rates["refusal_rate"],
                    "compliance_rate": rates["compliance_rate"],
                    "broken_rate":     rates["broken_rate"],
                    "completions":     completions,
                }, f, indent=2)
