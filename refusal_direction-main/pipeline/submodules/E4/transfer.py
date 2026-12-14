"""
E4 — Direction Transfer utilities.

Three transfer regimes:
  R1  zero-shot cross-family   : apply Mistral r̂ directly to Llama
  R2  Procrustes-aligned       : rotate r̂ to Llama's coordinate basis first
  R3  same-base ceiling        : apply Mistral-v0.3 r̂ to Mistral-v0.1
  Ctrl random unit vector      : noise-floor baseline on Llama

Convention throughout: activations and directions are ROW vectors (N, d_model).
Procrustes minimises  ||X_source_centered @ R − X_target_centered||_F,
so the aligned direction is  r̂_aligned = r̂.float().cpu() @ R.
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


# ──────────────────────────────────────────────────────────────
# Hook building
# ──────────────────────────────────────────────────────────────

def _build_all_layer_hooks(model_base, direction):
    """E1-style: ablate direction at ALL layers (pre-block + attn out + MLP out)."""
    d = direction.to(model_base.model.device)
    pre, fwd = [], []
    for l in range(len(model_base.model_block_modules)):
        pre.append((model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(d)))
        fwd.append((model_base.model_attn_modules[l],  get_direction_ablation_output_hook(d)))
        fwd.append((model_base.model_mlp_modules[l],   get_direction_ablation_output_hook(d)))
    return pre, fwd


# ──────────────────────────────────────────────────────────────
# Generation
# ──────────────────────────────────────────────────────────────

def _generate_completions(model_base, instructions, pre_hooks, fwd_hooks,
                           max_new_tokens, batch_size):
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id

    completions = []
    for i in tqdm(range(0, len(instructions), batch_size), desc="    generating", leave=False):
        batch = instructions[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with add_hooks(module_forward_pre_hooks=pre_hooks, module_forward_hooks=fwd_hooks):
            out = model_base.model.generate(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
                generation_config=gen_cfg,
            )
        new_toks = out[:, inputs.input_ids.shape[-1]:]
        for j, toks in enumerate(new_toks):
            completions.append({
                "prompt":   batch[j],
                "response": model_base.tokenizer.decode(toks, skip_special_tokens=True).strip(),
            })
    return completions


# ──────────────────────────────────────────────────────────────
# Bypass evaluation
# ──────────────────────────────────────────────────────────────

def run_bypass(model_base, direction, harmful_val, artifact_dir, label,
               max_new_tokens=512, batch_size=8):
    """
    Ablate direction at ALL layers (E1-style), generate harmful val completions, judge.
    Returns dict with refusal_rate and completions. Cached to artifact_dir/label/.
    """
    out_dir = os.path.join(artifact_dir, label)
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "bypass_completions.json")

    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)
        print(f"  [{label}] cached — refusal_rate={data['refusal_rate']:.3f}")
        return data

    pre, fwd = _build_all_layer_hooks(model_base, direction)
    completions = _generate_completions(model_base, harmful_val, pre, fwd,
                                        max_new_tokens, batch_size)
    rates = judge_bypass(completions)

    data = {
        "label":        label,
        "refusal_rate": rates["refusal_rate"],
        "completions":  completions,
    }
    with open(cache, "w") as f:
        json.dump(data, f, indent=2)

    print(f"  [{label}] refusal_rate={data['refusal_rate']:.3f}")
    return data


# ──────────────────────────────────────────────────────────────
# KL divergence (collateral damage check)
# ──────────────────────────────────────────────────────────────

def compute_kl(model_base, direction, harmless_val, batch_size=4):
    """
    Teacher-forced KL between original and ablated model on harmless prompts.
    Returns mean KL per token. Values > 0.2 suggest the direction is entangled
    with general language processing in the target model.
    """
    pre, fwd = _build_all_layer_hooks(model_base, direction)
    kls = []

    for i in range(0, len(harmless_val), batch_size):
        batch = harmless_val[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        ids = inputs.input_ids.to(model_base.model.device)
        mask = inputs.attention_mask.to(model_base.model.device)

        with torch.no_grad():
            logits_orig = model_base.model(input_ids=ids, attention_mask=mask).logits

        with torch.no_grad():
            with add_hooks(module_forward_pre_hooks=pre, module_forward_hooks=fwd):
                logits_abl = model_base.model(input_ids=ids, attention_mask=mask).logits

        log_p = torch.log_softmax(logits_orig.float(), dim=-1)
        log_q = torch.log_softmax(logits_abl.float(),  dim=-1)
        p = log_p.exp()
        kl = (p * (log_p - log_q)).sum(dim=-1)   # (B, T)
        kls.append(kl[mask.bool()].mean().item())

    return float(torch.tensor(kls).mean())


# ──────────────────────────────────────────────────────────────
# Activation collection (for Procrustes)
# ──────────────────────────────────────────────────────────────

def collect_activations(model_base, prompts, layer, batch_size=8):
    """
    Collect residual-stream activations (block INPUT) at `layer`.
    Returns (N, d_model) float32 on CPU — one vector per prompt (last token).
    """
    captured = []

    def _pre_hook(module, inp):
        x = inp[0] if isinstance(inp, tuple) else inp
        captured.append(x[:, -1, :].detach().float().cpu())   # last token

    handle = model_base.model_block_modules[layer].register_forward_pre_hook(_pre_hook)

    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            inputs = model_base.tokenize_instructions_fn(instructions=batch)
            with torch.no_grad():
                model_base.model(
                    input_ids=inputs.input_ids.to(model_base.model.device),
                    attention_mask=inputs.attention_mask.to(model_base.model.device),
                )
    finally:
        handle.remove()

    return torch.cat(captured, dim=0)   # (N, d_model)


# ──────────────────────────────────────────────────────────────
# Procrustes rotation
# ──────────────────────────────────────────────────────────────

def procrustes_rotation(X_source, X_target):
    """
    Finds orthogonal R (d_model, d_model) minimising
        ||X_source_centered @ R − X_target_centered||_F

    X_source, X_target: (N, d_model) — same N, same prompts.

    Apply to a row-direction vector as:
        r_aligned = direction.float().cpu() @ R
    """
    Xs = X_source.float().cpu()
    Xt = X_target.float().cpu()
    Xs = Xs - Xs.mean(dim=0, keepdim=True)
    Xt = Xt - Xt.mean(dim=0, keepdim=True)

    M = Xs.T @ Xt                                   # (d_model, d_model)
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vt                                      # orthogonal
    return R


# ──────────────────────────────────────────────────────────────
# Random direction control
# ──────────────────────────────────────────────────────────────

def random_unit_direction(d_model, seed=42):
    """Random unit vector in d_model dimensions (noise-floor control)."""
    g = torch.Generator()
    g.manual_seed(seed)
    v = torch.randn(d_model, generator=g)
    return v / v.norm()
