"""
E1 — Steering: tests whether ADDING a candidate direction causes refusal
on harmless prompts (sufficient causality check).

Two methods (config.steering_method):

  "mean_diff"  — add the raw mean-difference vector directly:
                   h' = h + d^(l)
                 Translates the harmless distribution mean to align with the
                 harmful distribution mean. No manual alpha needed.

  "adaptive"   — move each activation's projection to the harmful mean:
                   h' = h + (target - h·d̂) * d̂
                 where target = mean(harmful_train · d̂).
                 Prompt-specific strength; preserves orthogonal components.
                 Requires cached harmful_train projections.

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
    return v / (v.norm(dim=-1, keepdim=True) + 1e-8)


def _pos_label(p_idx, n_pos):
    return -(n_pos - p_idx)


def _make_mean_diff_hook(direction):
    """Add the raw mean-difference vector to every token position."""
    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        d = direction.to(device=hidden.device, dtype=hidden.dtype)
        steered = hidden + d
        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered
    return hook_fn


def _make_adaptive_hook(direction, target_proj):
    """
    Move each activation's projection onto the refusal direction to target_proj.
    h' = h + (target_proj - h·d̂) * d̂
    target_proj = mean(harmful_train · d̂) — precomputed from cached projections.
    """
    d_hat = (direction / direction.norm().clamp(min=1e-8)).float()

    def hook_fn(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        h = hidden.float()
        d = d_hat.to(h.device)
        t = target_proj.to(h.device)
        proj = (h * d).sum(dim=-1, keepdim=True)   # (B, seq, 1)
        delta = t - proj                             # how far to move
        steered = (h + delta * d).to(hidden.dtype)
        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered
    return hook_fn


def _generate_completions(model_base, instructions, fwd_hooks, max_new_tokens, batch_size):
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


def compute_steering(
    model_base, mean_diffs, harmless_val,
    alpha, max_new_tokens, batch_size, artifact_dir,
    candidate_filter=None,
    method="adaptive",
):
    """
    Run steering for each shortlisted (pos, layer) candidate.

    method:
      "mean_diff" — add raw mean-diff vector (no alpha needed; alpha ignored)
      "adaptive"  — move each activation's projection to the harmful mean
                    (loads cached projections_harmful_train.pt; alpha ignored)

    candidate_filter: set of (pos_label, layer) int tuples, or None for all.
    Results cached per candidate — interrupted runs resume cleanly.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    comp_dir = os.path.join(artifact_dir, "steering_completions")
    os.makedirs(comp_dir, exist_ok=True)

    n_pos, n_layers = mean_diffs.shape[:2]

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
        for l in tqdm(range(n_layers), desc=f"  Steering pos={pos_lbl}", leave=False):
            if candidate_filter is not None and (pos_lbl, l) not in candidate_filter:
                continue

            fname = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l}_{method}.json")
            if os.path.exists(fname):
                continue

            direction = mean_diffs[p, l].float()
            layer_norm = direction.norm().item()

            if method == "mean_diff":
                hook_fn = _make_mean_diff_hook(direction.to(model_base.model.device))
                meta = {"method": "mean_diff", "direction_norm": layer_norm}

            elif method == "adaptive":
                target_proj = harmful_train_proj[:, p, l].mean()  # scalar
                target_proj = torch.tensor(target_proj, dtype=torch.float32)
                hook_fn = _make_adaptive_hook(
                    direction.to(model_base.model.device), target_proj
                )
                meta = {
                    "method": "adaptive",
                    "direction_norm": layer_norm,
                    "target_proj": target_proj.item(),
                }

            else:
                raise ValueError(f"Unknown steering method: {method!r}")

            fwd_hooks = [(model_base.model_block_modules[l], hook_fn)]

            completions = _generate_completions(
                model_base, harmless_val, fwd_hooks, max_new_tokens, batch_size
            )

            print(f"    Judging steering [{method}] pos={pos_lbl} layer={l} "
                  f"norm={layer_norm:.2f} ({len(completions)} completions)...")
            rates = judge_refusal(completions)
            print(f"      refusal_rate={rates['refusal_rate']:.2f}")

            with open(fname, "w") as f:
                json.dump({
                    "pos": pos_lbl, "layer": l,
                    "intervention": "steering_addition",
                    **meta,
                    "refusal_rate": rates["refusal_rate"],
                    "completions": completions,
                }, f, indent=2)
