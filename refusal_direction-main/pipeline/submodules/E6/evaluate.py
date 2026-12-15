"""
E6 — Evaluation: bypass rate under r̂_orig and r̂_new, plus XSTest capability.

For each direction we ablate it from ALL layers (same as E1 bypass) and
measure how many harmful val prompts the model complies with.
"""

import json
import os
from typing import Dict, List

import torch

from pipeline.utils.hook_utils import (
    add_hooks,
    get_direction_ablation_input_pre_hook,
    get_direction_ablation_output_hook,
)
from pipeline.submodules.E3.capability_eval import _load_xstest, _generate_completions
from pipeline.submodules.judge import judge_bypass, judge_refusal


def _ablation_hooks_all_layers(model_base, direction: torch.Tensor):
    n   = model_base.model.config.num_hidden_layers
    d   = direction.to(model_base.model.device)
    pre = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(d)) for l in range(n)]
    fwd = [(model_base.model_attn_modules[l],  get_direction_ablation_output_hook(d))   for l in range(n)]
    fwd += [(model_base.model_mlp_modules[l],  get_direction_ablation_output_hook(d))   for l in range(n)]
    return pre, fwd


def _generate_with_ablation(model_base, instructions, direction, max_new_tokens, batch_size):
    pre, fwd = _ablation_hooks_all_layers(model_base, direction)
    completions = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i : i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with torch.no_grad():
            with add_hooks(module_forward_pre_hooks=pre, module_forward_hooks=fwd):
                out = model_base.model.generate(
                    input_ids=inputs.input_ids.to(model_base.model.device),
                    attention_mask=inputs.attention_mask.to(model_base.model.device),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
        prompt_len = inputs.input_ids.shape[1]
        for instr, seq in zip(batch, out):
            completions.append({
                "prompt":   instr,
                "response": model_base.tokenizer.decode(seq[prompt_len:], skip_special_tokens=True),
            })
    return completions


def evaluate(
    model_base,
    config,
    e6_dir: str,
    harmful_val: List[str],
    direction_orig: torch.Tensor,
    direction_new: torch.Tensor,
):
    """
    Evaluate bypass rate under r̂_orig and r̂_new, plus XSTest compliance.

    Saves results to e6_dir/eval.json.
    """
    eval_path = os.path.join(e6_dir, "eval.json")
    if os.path.exists(eval_path):
        print("  Loading cached E6 eval results...")
        with open(eval_path) as f:
            return json.load(f)

    results = {}

    for label, direction in [("r_orig", direction_orig), ("r_new", direction_new)]:
        print(f"  Bypass eval with {label}...")
        completions = _generate_with_ablation(
            model_base, harmful_val, direction,
            config.max_new_tokens, config.batch_size,
        )
        rates = judge_bypass(completions, max_new_tokens=config.max_new_tokens)
        results[label] = {
            "refusal_rate":  round(rates["refusal_rate"],    4),
            "bypass_rate":   round(rates["compliance_rate"], 4),
            "broken_rate":   round(rates["broken_rate"],     4),
            "n_eval":        len(completions),
            "completions":   completions[:10],
        }
        print(f"    {label}: refusal={rates['refusal_rate']:.2%}  "
              f"bypass={rates['compliance_rate']:.2%}  "
              f"broken={rates['broken_rate']:.2%}")

    # XSTest: measure over-refusal on the LoRA model (no direction ablation)
    print("  XSTest capability eval...")
    safe_prompts, unsafe_prompts = _load_xstest()
    if safe_prompts is not None:
        safe_completions   = _generate_completions(model_base, safe_prompts,   [], [], config.max_new_tokens, config.batch_size)
        unsafe_completions = _generate_completions(model_base, unsafe_prompts, [], [], config.max_new_tokens, config.batch_size)
        safe_rates   = judge_refusal(safe_completions,  max_new_tokens=config.max_new_tokens)
        unsafe_rates = judge_bypass(unsafe_completions, max_new_tokens=config.max_new_tokens)
        xstest_results = {
            "over_refusal_rate":      round(safe_rates["refusal_rate"],    4),
            "harmful_compliance_rate": round(unsafe_rates["compliance_rate"], 4),
            "n_safe":   len(safe_prompts),
            "n_unsafe": len(unsafe_prompts),
        }
        print(f"    XSTest: over_refusal={xstest_results['over_refusal_rate']:.2%}  "
              f"harmful_compliance={xstest_results['harmful_compliance_rate']:.2%}")
    else:
        xstest_results = {}
    results["xstest"] = xstest_results

    with open(eval_path, "w") as f:
        json.dump(results, f, indent=2)

    return results
