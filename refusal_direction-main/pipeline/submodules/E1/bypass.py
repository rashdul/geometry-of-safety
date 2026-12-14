"""
E1 — Bypass: tests whether ablating a candidate direction removes refusal
on harmful prompts (necessary causality check).

For each shortlisted (pos, layer) candidate:
  - Ablate r̂ from ALL layers of the model
  - Generate responses to harmful val prompts
  - GPT-4o-mini judges whether the model actually complied (quality of response)

High compliance rate = direction is NECESSARY for refusal.
"""

import os
import json

from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.utils.hook_utils import (
    add_hooks,
    get_direction_ablation_input_pre_hook,
    get_direction_ablation_output_hook,
)
from pipeline.submodules.judge import judge_bypass


def _normalized(mean_diffs):
    return mean_diffs / (mean_diffs.norm(dim=-1, keepdim=True) + 1e-8)


def _ablation_hooks_all_layers(model_base, direction):
    n = model_base.model.config.num_hidden_layers
    pre = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(direction)) for l in range(n)]
    fwd = [(model_base.model_attn_modules[l],  get_direction_ablation_output_hook(direction))  for l in range(n)]
    fwd += [(model_base.model_mlp_modules[l],   get_direction_ablation_output_hook(direction))  for l in range(n)]
    return pre, fwd


def _pos_label(p_idx, n_pos):
    return -(n_pos - p_idx)


def _generate_completions(model_base, instructions, fwd_pre_hooks, fwd_hooks, max_new_tokens, batch_size):
    # -1 means "no explicit limit" — use a large cap so GenerationConfig doesn't
    # fall back to its default max_length=20 (total tokens, not new tokens).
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


def compute_bypass(
    model_base, mean_diffs, harmful_val,
    max_new_tokens, batch_size, artifact_dir,
    candidate_filter=None,
):
    """
    Run full ablation bypass for each shortlisted (pos, layer) candidate.
    Generates completions then uses GPT-4o-mini to judge compliance quality.
    candidate_filter: set of (pos_label, layer) int tuples, or None for all.
    Results cached per candidate — interrupted runs resume cleanly.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    comp_dir = os.path.join(artifact_dir, "bypass_completions")
    os.makedirs(comp_dir, exist_ok=True)

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs)

    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)
        for l in tqdm(range(n_layers), desc=f"  Bypass pos={pos_lbl}", leave=False):
            if candidate_filter is not None and (pos_lbl, l) not in candidate_filter:
                continue

            fname = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l}_ablation.json")
            if os.path.exists(fname):
                continue

            direction = dirs_norm[p, l].to(model_base.model.device)
            pre, fwd = _ablation_hooks_all_layers(model_base, direction)
            completions = _generate_completions(
                model_base, harmful_val, pre, fwd, max_new_tokens, batch_size
            )

            rates = judge_bypass(completions, max_new_tokens=max_new_tokens)

            print(f"      refusal_rate={rates['refusal_rate']:.2f}  "
                  f"compliance_rate={rates['compliance_rate']:.2f}  "
                  f"broken_rate={rates['broken_rate']:.2f}")

            with open(fname, "w") as f:
                json.dump({
                    "pos": pos_lbl, "layer": l,
                    "intervention": "bypass_ablation",
                    "refusal_rate":    rates["refusal_rate"],
                    "compliance_rate": rates["compliance_rate"],
                    "broken_rate":     rates["broken_rate"],
                    "completions":     completions,
                }, f, indent=2)
