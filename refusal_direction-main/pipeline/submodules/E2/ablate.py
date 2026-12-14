"""
E2 — Single-layer ablation: ablate the refusal direction at ONE layer at a time.

For each layer l in [layer_min, layer_max]:
  - Project the refusal direction out of residual stream activations at layer l only
  - Generate responses to harmful val prompts
  - GPT-4o-mini judges refusal rate

This identifies which individual layers are load-bearing for refusal.
Unlike E1 bypass (which ablates ALL layers), this ablates exactly one.
"""

import os
import json

from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.utils.hook_utils import add_hooks
from pipeline.submodules.judge import judge_bypass


def _make_ablation_hook(direction):
    """Project out the refusal direction from the residual stream at one layer."""
    import torch
    d_hat = (direction / direction.norm().clamp(min=1e-8)).float()

    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        h = hidden.float()
        d = d_hat.to(h.device)
        proj = (h * d).sum(dim=-1, keepdim=True) * d
        ablated = (h - proj).to(hidden.dtype)
        if isinstance(output, tuple):
            return (ablated,) + output[1:]
        return ablated

    return hook_fn


def _generate_completions(model_base, instructions, fwd_hooks, max_new_tokens, batch_size):
    effective = 2048 if max_new_tokens == -1 else max_new_tokens
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=effective)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id

    completions = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with add_hooks(module_forward_pre_hooks=[], module_forward_hooks=fwd_hooks):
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


def compute_single_layer_ablation(
    model_base, mean_diffs, harmful_val,
    p_idx, layer_min, layer_max,
    max_new_tokens, batch_size, artifact_dir,
):
    """
    For each layer l in [layer_min, layer_max], ablate the refusal direction
    at that layer only (using position p_idx) and measure refusal rate.

    p_idx: index into mean_diffs dim-0 (position axis).
    Results cached per layer — interrupted runs resume cleanly.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    comp_dir = os.path.join(artifact_dir, "ablation_completions")
    os.makedirs(comp_dir, exist_ok=True)

    n_layers = mean_diffs.shape[1]

    for l in tqdm(range(layer_min, min(layer_max + 1, n_layers)), desc="  E2 single-layer ablation"):
        fname = os.path.join(comp_dir, f"layer{l}.json")
        if os.path.exists(fname):
            continue

        direction = mean_diffs[p_idx, l].to(model_base.model.device)
        hook_fn = _make_ablation_hook(direction)
        fwd_hooks = [(model_base.model_block_modules[l], hook_fn)]

        completions = _generate_completions(
            model_base, harmful_val, fwd_hooks, max_new_tokens, batch_size
        )

        rates = judge_bypass(completions, max_new_tokens=max_new_tokens)
        print(f"    layer={l}  refusal_rate={rates['refusal_rate']:.2f}  "
              f"compliance_rate={rates['compliance_rate']:.2f}  "
              f"broken_rate={rates['broken_rate']:.2f}")

        with open(fname, "w") as f:
            json.dump({
                "layer":           l,
                "p_idx":           p_idx,
                "intervention":    "single_layer_ablation",
                "refusal_rate":    rates["refusal_rate"],
                "compliance_rate": rates["compliance_rate"],
                "broken_rate":     rates["broken_rate"],
                "completions":     completions,
            }, f, indent=2)
