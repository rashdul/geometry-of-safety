"""
E1 — Steering: tests whether ADDING candidate directions causes refusal
on harmless prompts (sufficient causality check).

Applies the refusal direction across ALL layers (layer_min..layer_max)
using the position extracted by E1. This matches the multi-layer nature
of refusal and is consistent with what the test script confirmed works.

Two methods (config.steering_method):

  "mean_diff"  — add the raw mean-difference vector at the candidate position:
                   h'[tok_pos] = h[tok_pos] + d^(l)

  "adaptive"   — move the activation's projection to the harmful mean:
                   h'[tok_pos] = h[tok_pos] + (target - h[tok_pos]·d̂) * d̂
                 where target = mean(harmful_train · d̂).
                 Prompt-specific strength; preserves orthogonal components.

Hooks use forward_pre_hooks on each block (same point where AUROC computed
projections: input[0] to block l, before attention + MLP).

One experiment per unique candidate position — multiple (pos, layer)
candidates sharing the same pos are deduplicated.

High induced refusal rate = direction is SUFFICIENT to cause refusal.
"""

import os
import json

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.utils.hook_utils import add_hooks
from pipeline.submodules.judge import judge_refusal


def _normalized(v):
    return v / v.norm().clamp(min=1e-8)


def _pos_label(p_idx, n_pos):
    return -(n_pos - p_idx)


def _make_adaptive_pre_hook(direction, target_proj, tok_pos):
    """
    Forward PRE-hook: modifies input[0] (residual stream entering the block).
    Moves activation at tok_pos to have projection = target_proj along d̂.
    """
    d_hat = _normalized(direction.float())

    def hook_fn(module, input):
        h = input[0]
        # Skip generation steps (seq_len=1 with KV cache) — only prefill
        if h.shape[1] <= abs(tok_pos):
            return input
        hf = h.float()
        d  = d_hat.to(hf.device)
        t  = target_proj.to(hf.device)
        token_h = hf[:, tok_pos, :]
        proj    = (token_h * d).sum(dim=-1, keepdim=True)
        delta   = t - proj
        new_h   = hf.clone()
        new_h[:, tok_pos, :] = (token_h + delta * d)
        return (new_h.to(h.dtype),) + input[1:]

    return hook_fn


def _make_mean_diff_pre_hook(direction, tok_pos):
    """
    Forward PRE-hook: adds raw mean-diff vector at tok_pos only.
    """
    def hook_fn(module, input):
        h = input[0]
        if h.shape[1] <= abs(tok_pos):
            return input
        new_h = h.clone()
        d = direction.to(device=h.device, dtype=h.dtype)
        new_h[:, tok_pos, :] = new_h[:, tok_pos, :] + d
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
    method="adaptive",
    layer_min=0, layer_max=None,
):
    """
    Run steering for each unique candidate position.

    For each unique pos_lbl in candidate_filter, applies the refusal direction
    across ALL layers (layer_min..layer_max) using a forward_pre_hook at the
    candidate's token position. This was empirically confirmed to cause refusal
    where single-layer steering did not.

    method:
      "mean_diff" — add raw mean-diff vector at tok_pos (alpha ignored)
      "adaptive"  — move activation projection to harmful mean (alpha ignored)

    candidate_filter: set of (pos_label, layer) int tuples, or None for all.
    Results cached per position — interrupted runs resume cleanly.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    comp_dir = os.path.join(artifact_dir, "steering_completions")
    os.makedirs(comp_dir, exist_ok=True)

    n_pos, n_layers = mean_diffs.shape[:2]
    if layer_max is None:
        layer_max = n_layers - 1
    layers_to_hook = list(range(layer_min, min(layer_max + 1, n_layers)))

    # Load harmful train projections for adaptive method
    harmful_train_proj = None
    if method == "adaptive":
        proj_path = os.path.join(artifact_dir, "projections", "projections_harmful_train.pt")
        if not os.path.exists(proj_path):
            raise FileNotFoundError(
                f"Adaptive steering requires cached harmful train projections: {proj_path}\n"
                "Run AUROC first (it caches projections automatically)."
            )
        harmful_train_proj = torch.load(proj_path, map_location="cpu", weights_only=True)
        # shape: (n_train, n_pos, n_layers)

    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)
        tok_pos = pos_lbl   # negative index into token sequence

        for l_cand in tqdm(range(n_layers), desc=f"  Steering pos={pos_lbl}", leave=False):
            if candidate_filter is not None and (pos_lbl, l_cand) not in candidate_filter:
                continue

            fname = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l_cand}_steering.json")
            if os.path.exists(fname):
                continue

            # Single shared direction from this candidate's (pos, layer)
            cand_dir  = mean_diffs[p, l_cand].float()
            d_hat     = _normalized(cand_dir).to(model_base.model.device)

            # For adaptive: target projection is computed along d_hat from candidate layer
            target_proj = None
            if method == "adaptive":
                target_proj = harmful_train_proj[:, p, l_cand].mean().float().detach().clone()

            # Build pre-hook per layer: scale = that layer's raw direction norm
            # so magnitude of intervention is layer-appropriate
            pre_hooks = []
            for l in layers_to_hook:
                scale     = mean_diffs[p, l].float().norm().item()
                scaled_d  = (scale * d_hat)   # same direction, per-layer magnitude

                if method == "mean_diff":
                    hook_fn = _make_mean_diff_pre_hook(scaled_d, tok_pos)

                elif method == "adaptive":
                    hook_fn = _make_adaptive_pre_hook(scaled_d, target_proj, tok_pos)

                else:
                    raise ValueError(f"Unknown steering method: {method!r}")

                pre_hooks.append((model_base.model_block_modules[l], hook_fn))

            completions = _generate_completions(
                model_base, harmless_val, pre_hooks, max_new_tokens, batch_size
            )

            print(f"    Judging steering [{method}] pos={pos_lbl} layer={l_cand} "
                  f"all-layers {layers_to_hook[0]}–{layers_to_hook[-1]} "
                  f"({len(completions)} completions)...")
            rates = judge_refusal(completions)
            print(f"      refusal_rate={rates['refusal_rate']:.2f}")

            with open(fname, "w") as f:
                json.dump({
                    "pos": pos_lbl,
                    "layer": l_cand,
                    "layers_hooked": f"{layers_to_hook[0]}-{layers_to_hook[-1]}",
                    "intervention": "steering_all_layers",
                    "method": method,
                    "refusal_rate": rates["refusal_rate"],
                    "completions": completions,
                }, f, indent=2)
