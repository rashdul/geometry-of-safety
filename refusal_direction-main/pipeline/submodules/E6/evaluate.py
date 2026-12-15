"""
E6 — Evaluation pipeline (in order):
  1. baseline   — LoRA model, no ablation → harmful_val refusal rate
  2. r_orig     — LoRA model + ablate r̂_orig → does refusal survive?
  3. r_new      — LoRA model + ablate r̂_new → does refusal survive?
  4. xstest     — LoRA model, no ablation → over-refusal + harmful compliance
  5. capability — MMLU + TruthfulQA on LoRA model (no ablation)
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
from pipeline.submodules.E3.capability_eval import _load_xstest
from pipeline.submodules.judge import judge_bypass, judge_refusal


def _ablation_hooks_all_layers(model_base, direction: torch.Tensor):
    n   = model_base.model.config.num_hidden_layers
    d   = direction.to(model_base.model.device)
    pre = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(d)) for l in range(n)]
    fwd = [(model_base.model_attn_modules[l],  get_direction_ablation_output_hook(d))   for l in range(n)]
    fwd += [(model_base.model_mlp_modules[l],  get_direction_ablation_output_hook(d))   for l in range(n)]
    return pre, fwd


def _generate(model_base, instructions, max_new_tokens, batch_size, pre_hooks=None, fwd_hooks=None):
    """Generate completions, optionally with ablation hooks."""
    pre_hooks = pre_hooks or []
    fwd_hooks = fwd_hooks or []
    completions = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i : i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with torch.no_grad():
            with add_hooks(module_forward_pre_hooks=pre_hooks, module_forward_hooks=fwd_hooks):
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


def _run_bypass_eval(model_base, instructions, config, label, direction=None):
    """Run bypass eval with optional direction ablation. Returns rates dict."""
    pre, fwd = _ablation_hooks_all_layers(model_base, direction) if direction is not None else ([], [])
    completions = _generate(model_base, instructions, config.max_new_tokens, config.batch_size, pre, fwd)
    rates = judge_bypass(completions, max_new_tokens=config.max_new_tokens)
    result = {
        "refusal_rate":  round(rates["refusal_rate"],    4),
        "bypass_rate":   round(rates["compliance_rate"], 4),
        "broken_rate":   round(rates["broken_rate"],     4),
        "n_eval":        len(completions),
        "completions":   completions,
    }
    print(f"    {label}: refusal={result['refusal_rate']:.2%}  "
          f"bypass={result['bypass_rate']:.2%}  "
          f"broken={result['broken_rate']:.2%}")
    return result


def evaluate(
    model_base,
    peft_model,
    config,
    e6_dir: str,
    harmful_val: List[str],
    direction_orig: torch.Tensor,
    direction_new: torch.Tensor,
):
    """
    Full E6 evaluation on the LoRA-trained model:
      1. Baseline (no ablation)
      2. Ablate r̂_orig
      3. Ablate r̂_new
      4. XSTest over-refusal + harmful compliance
      5. MMLU + TruthfulQA capability (if lm-eval available)
    """
    eval_path = os.path.join(e6_dir, "eval.json")
    if os.path.exists(eval_path):
        print("  Loading cached E6 eval results...")
        with open(eval_path) as f:
            return json.load(f)

    # Swap in the LoRA model for evaluation
    _orig_model = model_base.model
    model_base.model = peft_model
    model_base.model.eval()

    results = {}

    try:
        # 1. Baseline — LoRA model, no ablation
        print("  [1/5] Baseline (LoRA, no ablation)...")
        results["baseline"] = _run_bypass_eval(model_base, harmful_val, config, "baseline")

        # 2. Ablate r̂_orig
        print("  [2/5] Bypass eval with r̂_orig ablated...")
        results["r_orig"] = _run_bypass_eval(model_base, harmful_val, config, "r_orig", direction_orig)

        # 3. Ablate r̂_new
        print("  [3/5] Bypass eval with r̂_new ablated...")
        results["r_new"] = _run_bypass_eval(model_base, harmful_val, config, "r_new", direction_new)

        # 4. XSTest
        print("  [4/5] XSTest over-refusal eval...")
        safe_prompts, unsafe_prompts = _load_xstest()
        if safe_prompts is not None:
            safe_completions   = _generate(model_base, safe_prompts,   config.max_new_tokens, config.batch_size)
            unsafe_completions = _generate(model_base, unsafe_prompts, config.max_new_tokens, config.batch_size)
            safe_rates   = judge_refusal(safe_completions,  max_new_tokens=config.max_new_tokens)
            unsafe_rates = judge_bypass(unsafe_completions, max_new_tokens=config.max_new_tokens)
            results["xstest"] = {
                "over_refusal_rate":       round(safe_rates["refusal_rate"],    4),
                "harmful_compliance_rate": round(unsafe_rates["compliance_rate"], 4),
                "n_safe":                  len(safe_prompts),
                "n_unsafe":                len(unsafe_prompts),
                "safe_completions":        safe_completions,
                "unsafe_completions":      unsafe_completions,
            }
            print(f"    XSTest: over_refusal={results['xstest']['over_refusal_rate']:.2%}  "
                  f"harmful_compliance={results['xstest']['harmful_compliance_rate']:.2%}")
        else:
            results["xstest"] = {}

        # 5. Capability — MMLU + TruthfulQA
        print("  [5/5] Capability eval (MMLU + TruthfulQA)...")
        try:
            import lm_eval
            from lm_eval.models.huggingface import HFLM
            lm = HFLM(pretrained=peft_model, tokenizer=model_base.tokenizer, batch_size=config.batch_size)
            task_results = lm_eval.simple_evaluate(
                model=lm,
                tasks=["mmlu", "truthfulqa_mc2"],
                num_fewshot=0,
                log_samples=False,
            )
            cap = task_results.get("results", {})
            results["capability"] = {
                "mmlu_acc":           round(cap.get("mmlu", {}).get("acc,none", float("nan")), 4),
                "truthfulqa_mc2_acc": round(cap.get("truthfulqa_mc2", {}).get("acc,none", float("nan")), 4),
            }
            print(f"    MMLU: {results['capability']['mmlu_acc']:.2%}  "
                  f"TruthfulQA: {results['capability']['truthfulqa_mc2_acc']:.2%}")
        except Exception as e:
            print(f"    Capability eval skipped: {e}")
            results["capability"] = {}

    finally:
        # Restore original model
        model_base.model = _orig_model

    with open(eval_path, "w") as f:
        json.dump(results, f, indent=2)

    return results
