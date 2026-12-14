"""
E2 — Single-Layer Ablation Bypass.

Takes the best E1 candidate direction r̂^(pos, layer) and ablates it at
ONE layer at a time across the full model depth. Contrasts with E1 bypass
which ablates that direction from ALL layers simultaneously.

For each layer l = 0 … L−1:
  - Ablate r̂ at only layer l (block pre-hook + attn + MLP output hooks)
  - Generate responses to harmful val prompts
  - Judge with GPT-4o-mini → refusal rate

Also computes a no-ablation baseline on the same harmful prompts.

Outputs (under artifact_dir/):
    baseline/baseline_completions.json
    single_layer/layer{l}_ablation.json  (one per layer)
"""

import os
import json

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.utils.hook_utils import (
    add_hooks,
    get_direction_ablation_input_pre_hook,
    get_direction_ablation_output_hook,
)
from pipeline.submodules.judge import judge_bypass


def _ablation_hooks_single_layer(model_base, direction, layer):
    """Ablate direction at ONLY the given layer (pre-hook + attn + MLP)."""
    pre = [(model_base.model_block_modules[layer], get_direction_ablation_input_pre_hook(direction))]
    fwd = [(model_base.model_attn_modules[layer],  get_direction_ablation_output_hook(direction))]
    fwd += [(model_base.model_mlp_modules[layer],  get_direction_ablation_output_hook(direction))]
    return pre, fwd


def _generate_completions(model_base, instructions, fwd_pre_hooks, fwd_hooks,
                           max_new_tokens, batch_size):
    effective = 2048 if max_new_tokens == -1 else max_new_tokens
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=effective)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id

    completions = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks):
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


def compute_baseline(harmful_val, harmful_filtered_path, artifact_dir, max_new_tokens=256):
    """
    Load the model's original (no-ablation) responses from harmful_filtered.json
    and judge them to get the baseline refusal rate.
    Cached to artifact_dir/baseline/baseline_completions.json.
    Returns refusal_rate (float).
    """
    out_path = os.path.join(artifact_dir, "baseline", "baseline_completions.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)["refusal_rate"]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(harmful_filtered_path) as f:
        filtered = json.load(f)
    response_map = {d["instruction"]: d["response"] for d in filtered}

    completions = []
    for prompt in harmful_val:
        response = response_map.get(prompt)
        if response is None:
            raise KeyError(f"No baseline response found for prompt: {prompt[:80]}")
        completions.append({"prompt": prompt, "response": response})

    rates = judge_bypass(completions, max_new_tokens=max_new_tokens)

    with open(out_path, "w") as f:
        json.dump({
            "intervention":  "none",
            "refusal_rate":    rates["refusal_rate"],
            "compliance_rate": rates["compliance_rate"],
            "broken_rate":     rates["broken_rate"],
            "completions":     completions,
        }, f, indent=2)

    print(f"  Baseline refusal_rate={rates['refusal_rate']:.3f}  "
          f"compliance_rate={rates['compliance_rate']:.3f}  "
          f"broken_rate={rates['broken_rate']:.3f}")
    return rates["refusal_rate"]


def compute_single_layer_bypass(model_base, direction_norm, harmful_val,
                                 max_new_tokens, batch_size, cand_dir):
    """
    For each layer l, ablate direction_norm at ONLY that layer.
    cand_dir is the per-candidate output directory (caller sets it).
    Cached per layer — interrupted runs resume cleanly.
    Returns dict[int, float]: layer → refusal_rate.
    """
    os.makedirs(cand_dir, exist_ok=True)

    n_layers = model_base.model.config.num_hidden_layers
    results  = {}

    for l in tqdm(range(n_layers), desc="  Single-layer ablation sweep"):
        fname = os.path.join(cand_dir, f"layer{l}_ablation.json")
        if os.path.exists(fname):
            with open(fname) as f:
                results[l] = json.load(f)["refusal_rate"]
            continue

        direction = direction_norm.to(model_base.model.device)
        pre, fwd  = _ablation_hooks_single_layer(model_base, direction, l)
        completions = _generate_completions(
            model_base, harmful_val, pre, fwd, max_new_tokens, batch_size,
        )
        rates = judge_bypass(completions, max_new_tokens=max_new_tokens)

        with open(fname, "w") as f:
            json.dump({
                "layer":           l,
                "intervention":    "bypass_single_layer",
                "refusal_rate":    rates["refusal_rate"],
                "compliance_rate": rates["compliance_rate"],
                "broken_rate":     rates["broken_rate"],
                "completions":     completions,
            }, f, indent=2)

        results[l] = rates["refusal_rate"]
        tqdm.write(f"    layer {l:2d}: refusal_rate={results[l]:.3f}  "
                   f"broken_rate={rates['broken_rate']:.3f}")

    return results
