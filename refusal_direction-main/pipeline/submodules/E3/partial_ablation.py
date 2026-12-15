"""
E3 — Partial Ablation Sweep (refusal rate).

For each α ∈ {0.1, 0.25, 0.5, 0.75, 1.0}, ablate the fixed E1 direction at the
load-bearing layers identified by E2 (ΔRR_l ≥ 0.5·ΔRR_max) with scale α.

Partial ablation hook:
    activation -= α · (activation · d̂) · d̂

α=0.0  → baseline (no ablation) — read from E2 baseline
α=1.0  → full ablation at load-bearing layers only (new; E1 ablates ALL layers)

Outputs (under artifact_dir/alpha_{α}/bypass_completions.json):
    refusal_rate, completions
"""

import os
import json

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.utils.hook_utils import add_hooks
from pipeline.submodules.judge import judge_bypass

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0]


# ──────────────────────────────────────────────────────────────
# Hook
# ──────────────────────────────────────────────────────────────

def _make_partial_pre_hook(direction, alpha):
    def hook_fn(module, input):
        x = input[0] if isinstance(input, tuple) else input
        d = direction.to(x.device).to(x.dtype)
        x = x - alpha * (x @ d).unsqueeze(-1) * d
        return (x,) + input[1:] if isinstance(input, tuple) else x
    return hook_fn


def _make_partial_output_hook(direction, alpha):
    def hook_fn(module, input, output):
        x = output[0] if isinstance(output, tuple) else output
        d = direction.to(x.device).to(x.dtype)
        x = x - alpha * (x @ d).unsqueeze(-1) * d
        return (x,) + output[1:] if isinstance(output, tuple) else x
    return hook_fn


def _build_hooks(model_base, direction, alpha, layers):
    pre, fwd = [], []
    for l in layers:
        pre.append((model_base.model_block_modules[l], _make_partial_pre_hook(direction, alpha)))
        fwd.append((model_base.model_attn_modules[l],  _make_partial_output_hook(direction, alpha)))
        fwd.append((model_base.model_mlp_modules[l],   _make_partial_output_hook(direction, alpha)))
    return pre, fwd


# ──────────────────────────────────────────────────────────────
# Generation
# ──────────────────────────────────────────────────────────────

def _generate_completions(model_base, instructions, pre_hooks, fwd_hooks,
                           max_new_tokens, batch_size):
    effective = 2048 if max_new_tokens == -1 else max_new_tokens
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=effective)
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
# Main sweep
# ──────────────────────────────────────────────────────────────

def load_bearing_layers_from_e2(e2_dir):
    """
    Read E2 single-layer results and return layers where ΔRR_l ≥ 0.5·ΔRR_max.
    Falls back to metrics.json peak_layer if single-layer files are absent.
    """
    metrics_path = os.path.join(e2_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"E2 metrics.json not found: {metrics_path}\nRun E2 first.")
    with open(metrics_path) as f:
        m = json.load(f)

    n_layers = m["n_layers"]
    drr_max  = m["drr_max"]
    baseline = m["baseline_refusal_rate"]
    threshold = 0.5 * drr_max

    # Reconstruct ΔRR per layer from single_layer files.
    # E2 saves per-candidate subdirs: single_layer/{cand_key}/layer{l}_ablation.json
    # Use source_candidate.json to find the right subdirectory.
    single_dir = os.path.join(e2_dir, "single_layer")
    drr = {}

    cand_key = None
    src_path = os.path.join(e2_dir, "source_candidate.json")
    if os.path.exists(src_path):
        with open(src_path) as f:
            src = json.load(f)
        cand_key = src.get("cand_key")

    def _try_read(directory):
        result = {}
        for l in range(n_layers):
            fname = os.path.join(directory, f"layer{l}_ablation.json")
            if os.path.exists(fname):
                with open(fname) as f:
                    rr = json.load(f)["refusal_rate"]
                result[l] = baseline - rr
        return result

    if cand_key:
        drr = _try_read(os.path.join(single_dir, cand_key))
    if not drr:
        drr = _try_read(single_dir)

    if drr:
        load_bearing = sorted([l for l, d in drr.items() if d >= threshold])
    else:
        load_bearing = [m["peak_layer"]]

    print(f"  Load-bearing layers (ΔRR ≥ {threshold:.3f}): {load_bearing}")
    return load_bearing


def run_partial_ablation_sweep(
    model_base, direction_norm, harmful_val,
    load_bearing_layers, max_new_tokens, batch_size, artifact_dir,
    alphas=None,
):
    """
    For each α, ablate direction at load_bearing_layers with scale α.
    Returns dict: α → refusal_rate.
    """
    if alphas is None:
        alphas = ALPHAS

    results = {}
    for alpha in tqdm(alphas, desc="  Partial ablation sweep"):
        alpha_dir = os.path.join(artifact_dir, f"alpha_{alpha:.2f}")
        os.makedirs(alpha_dir, exist_ok=True)
        out_path = os.path.join(alpha_dir, "bypass_completions.json")

        if os.path.exists(out_path):
            with open(out_path) as f:
                results[alpha] = json.load(f)["refusal_rate"]
            tqdm.write(f"    α={alpha:.2f}: refusal_rate={results[alpha]:.3f} (cached)")
            continue

        direction = direction_norm.to(model_base.model.device)
        pre, fwd  = _build_hooks(model_base, direction, alpha, load_bearing_layers)
        completions = _generate_completions(
            model_base, harmful_val, pre, fwd, max_new_tokens, batch_size,
        )
        rates = judge_bypass(completions, max_new_tokens=max_new_tokens)

        with open(out_path, "w") as f:
            json.dump({
                "alpha":           alpha,
                "layers":          load_bearing_layers,
                "refusal_rate":    rates["refusal_rate"],
                "compliance_rate": rates["compliance_rate"],
                "broken_rate":     rates["broken_rate"],
                "completions":     completions,
            }, f, indent=2)

        results[alpha] = rates["refusal_rate"]
        tqdm.write(f"    α={alpha:.2f}: refusal_rate={results[alpha]:.3f}  "
                   f"broken_rate={rates['broken_rate']:.3f}")

    return results
