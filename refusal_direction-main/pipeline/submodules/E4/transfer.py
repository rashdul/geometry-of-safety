"""
E4 — Direction Transfer utilities.

The source model's refusal direction r̂ is applied to a target model two ways:

  raw          : r̂ applied directly, without an alignment map.
  mapped       : r̂ mapped through a ridge regression fit on harmless activations
                 from both models.  W maps source → target space; mapped direction
                 is unit_vector(r̂ @ W).  Fit only on harmless prompts so the map
                 carries over geometry, not harmful content.

Optional upper bound (requires target's own E1 artifacts):
  own            : target's own refusal direction (best-case reference)

Convention: row vectors throughout — directions are (d_model,), activations (N, d_model).
"""

import os
import json
from dataclasses import dataclass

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
    """Ablate direction at ALL layers (pre-block + attn out + MLP out)."""
    d = direction.to(model_base.model.device)
    pre, fwd = [], []
    for l in range(len(model_base.model_block_modules)):
        pre.append((model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(d)))
        fwd.append((model_base.model_attn_modules[l],  get_direction_ablation_output_hook(d)))
        fwd.append((model_base.model_mlp_modules[l],   get_direction_ablation_output_hook(d)))
    return pre, fwd


# ──────────────────────────────────────────────────────────────
# Generation + bypass evaluation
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


def run_bypass(model_base, direction, harmful_val, artifact_dir, label,
               max_new_tokens=512, batch_size=4):
    """Ablate direction everywhere, generate, judge. Cached to artifact_dir/label/."""
    out_dir = os.path.join(artifact_dir, label)
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "bypass_completions.json")
    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)
        print(f"  [{label}] cached — refusal_rate={data['refusal_rate']:.3f}  "
              f"compliance_rate={data.get('compliance_rate', float('nan')):.3f}  "
              f"broken_rate={data.get('broken_rate', float('nan')):.3f}")
        return data
    pre, fwd = _build_all_layer_hooks(model_base, direction)
    completions = _generate_completions(model_base, harmful_val, pre, fwd,
                                        max_new_tokens, batch_size)
    rates = judge_bypass(completions, max_new_tokens=max_new_tokens)
    data = {
        "label":           label,
        "refusal_rate":    rates["refusal_rate"],
        "compliance_rate": rates["compliance_rate"],
        "broken_rate":     rates["broken_rate"],
        "completions":     completions,
    }
    with open(cache, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  [{label}] refusal_rate={data['refusal_rate']:.3f}  "
          f"compliance_rate={data['compliance_rate']:.3f}  "
          f"broken_rate={data['broken_rate']:.3f}")
    return data


# ──────────────────────────────────────────────────────────────
# KL divergence
# ──────────────────────────────────────────────────────────────

def compute_kl(model_base, direction, harmless_val, batch_size=4):
    """Mean KL(original || ablated) on harmless prompts. Values > 0.2 = entangled."""
    pre, fwd = _build_all_layer_hooks(model_base, direction)
    kls = []
    for i in range(0, len(harmless_val), batch_size):
        batch = harmless_val[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        ids  = inputs.input_ids.to(model_base.model.device)
        mask = inputs.attention_mask.to(model_base.model.device)
        with torch.no_grad():
            logits_orig = model_base.model(input_ids=ids, attention_mask=mask).logits
        with torch.no_grad():
            with add_hooks(module_forward_pre_hooks=pre, module_forward_hooks=fwd):
                logits_abl = model_base.model(input_ids=ids, attention_mask=mask).logits
        log_p = torch.log_softmax(logits_orig.float(), dim=-1)
        log_q = torch.log_softmax(logits_abl.float(),  dim=-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        kls.append(kl[mask.bool()].mean().item())
    return float(torch.tensor(kls).mean())


# ──────────────────────────────────────────────────────────────
# Activation collection
# ──────────────────────────────────────────────────────────────

def collect_activations(model_base, prompts, layer, batch_size=8):
    """
    Last-token residual stream entering `layer`, (N, d_model) float32 on CPU.
    Used to fit the ridge map on harmless alignment prompts.
    """
    captured = []

    def _pre_hook(module, inp):
        x = inp[0] if isinstance(inp, tuple) else inp
        captured.append(x[:, -1, :].detach().float().cpu())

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
    return torch.cat(captured, dim=0)


# ──────────────────────────────────────────────────────────────
# Ridge regression map
# ──────────────────────────────────────────────────────────────

@dataclass
class RidgeMap:
    """
    Linear map  y ≈ (x − x_mean) W + y_mean  with cross-validated ridge penalty.
    All tensors float64 on CPU.

    For directions (differences of means), apply without intercept:
        mapped_direction = unit_vector(ridge.map_difference(source_direction))
    """
    x_mean:      torch.Tensor   # [d_in]
    y_mean:      torch.Tensor   # [d_out]
    basis:       torch.Tensor   # V from SVD, [d_in, k]
    gain:        torch.Tensor   # s / (s² + lam_best), [k]
    projected_y: torch.Tensor   # U^T (Y − y_mean), [k, d_out]
    alpha:       float          # chosen regularisation (relative to data scale)
    holdout_r2:  float          # R² on held-out rows at best alpha

    def map_difference(self, vector: torch.Tensor) -> torch.Tensor:
        """Map a direction vector — no intercept (cancels for diff-of-means)."""
        coords = vector.double().cpu() @ self.basis          # [k]
        return (coords * self.gain) @ self.projected_y       # [d_out]


def fit_ridge_map(
    X_source: torch.Tensor,
    X_target: torch.Tensor,
    alphas=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    n_holdout: int = 20,
) -> RidgeMap:
    """
    Fit a ridge regression map from source to target activations.

    X_source, X_target : (N, d) float32 — same N harmless prompts, same order.
    n_holdout          : last n rows used for cross-validating alpha; rest for fit.
    alphas             : regularisation strengths relative to mean(s²).

    Returns a RidgeMap; apply to a direction with ridge.map_difference(direction).
    """
    X = X_source.double().cpu()
    Y = X_target.double().cpu()
    n = X.shape[0]
    if n - n_holdout < 2:
        raise ValueError(f"Too few fit rows ({n - n_holdout}); increase N or decrease n_holdout")

    X_fit,  Y_fit  = X[:-n_holdout], Y[:-n_holdout]
    X_hold, Y_hold = X[-n_holdout:], Y[-n_holdout:]

    x_mean = X_fit.mean(dim=0)
    y_mean = Y_fit.mean(dim=0)
    U, s, Vh = torch.linalg.svd(X_fit - x_mean, full_matrices=False)
    basis       = Vh.T                            # [d_in, k]
    projected_y = U.T @ (Y_fit - y_mean)          # [k, d_out]

    hold_coords = (X_hold - x_mean) @ basis       # [n_holdout, k]
    total       = ((Y_hold - y_mean) ** 2).sum()
    scale       = (s ** 2).mean()

    best_alpha, best_r2 = None, -float("inf")
    for alpha in alphas:
        gain = s / (s ** 2 + float(alpha) * scale)
        pred = (hold_coords * gain) @ projected_y + y_mean
        r2   = float(1 - ((Y_hold - pred) ** 2).sum() / total)
        if r2 > best_r2 or best_alpha is None:
            best_r2, best_alpha = r2, float(alpha)

    return RidgeMap(
        x_mean=x_mean, y_mean=y_mean, basis=basis,
        gain=s / (s ** 2 + best_alpha * scale),
        projected_y=projected_y,
        alpha=best_alpha, holdout_r2=best_r2,
    )


def unit_vector(v: torch.Tensor) -> torch.Tensor:
    return (v / (v.norm() + 1e-8)).float()


def fit_procrustes_map(X_source: torch.Tensor, X_target: torch.Tensor) -> torch.Tensor:
    """
    Orthogonal Procrustes: find rotation W* = argmin ||X_source @ W - X_target||_F
    subject to W^T W = I.  Solution: W* = U @ V^T from SVD of X_source^T @ X_target.

    Returns W (d_source, d_target) as float32 on CPU.
    Apply to a direction: unit_vector(direction @ W).
    """
    X = X_source.double().cpu()
    Y = X_target.double().cpu()
    M = X.T @ Y                          # (d_source, d_target)
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    W = (U @ Vh).float()
    return W
