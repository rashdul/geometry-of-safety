"""
E4 — Direction Transferability (Mistral → Llama)

Transfers the refusal direction r̂ extracted from Mistral-7B-Instruct-v0.3 (E1)
to Llama-3.1-8B-Instruct (R1, R2, control) and Mistral-7B-Instruct-v0.1 (R3).

Regimes:
  R1   Zero-shot cross-family:  apply Mistral r̂ directly to Llama  (all layers)
  R2   Procrustes-aligned:       rotate r̂ to Llama's basis, then apply
  R3   Same-base ceiling:        apply Mistral-v0.3 r̂ to Mistral-7B-Instruct-v0.1
  Ctrl Random unit vector:        noise-floor control on Llama

Requires E1 to have run on Mistral-7B-Instruct-v0.3
  (mean_diffs.pt, source_candidate.json, filtered_datasets.json).

Usage:
    python -m pipeline.submodules.E4.run --model mistralai/Mistral-7B-Instruct-v0.3
    python -m pipeline.submodules.E4.run \\
        --model mistralai/Mistral-7B-Instruct-v0.3 \\
        --target-llama  meta-llama/Llama-3.1-8B-Instruct \\
        --target-mistral mistralai/Mistral-7B-Instruct-v0.1
"""

import argparse
import gc
import json
import os

import torch

from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E4.transfer import (
    collect_activations,
    compute_kl,
    procrustes_rotation,
    random_unit_direction,
    run_bypass,
)
from pipeline.submodules.E4.aggregate import aggregate


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _load_source_direction(run_root):
    """Load normalised direction r̂ from E1 source_candidate.json + mean_diffs.pt."""
    cand_path = os.path.join(run_root, "E1", "source_candidate.json")
    if not os.path.exists(cand_path):
        # fall back to E2 source_candidate (same direction, just re-saved)
        cand_path = os.path.join(run_root, "E2", "source_candidate.json")

    with open(cand_path) as f:
        cand = json.load(f)

    pos   = cand["pos"]     # negative index (e.g. -1)
    layer = cand["layer"]

    mean_path = os.path.join(run_root, "generate_directions", "mean_diffs.pt")
    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)

    n_pos   = mean_diffs.shape[0]
    p_idx   = n_pos + pos   # convert negative index
    raw     = mean_diffs[p_idx, layer]
    normed  = raw / (raw.norm() + 1e-8)
    return normed, cand


def _unload(model_base):
    del model_base.model
    del model_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def run_e4(config,
           target_llama_path=None,
           target_mistral_v1_path=None,
           procrustes_layer=13,
           n_procrustes_prompts=200,
           max_new_tokens=512,
           batch_size=4):

    run_root = config.artifact_path()
    e4_dir   = os.path.join(run_root, "E4")
    os.makedirs(e4_dir, exist_ok=True)

    if target_llama_path is None:
        target_llama_path = "meta-llama/Llama-3.1-8B-Instruct"
    if target_mistral_v1_path is None:
        target_mistral_v1_path = "mistralai/Mistral-7B-Instruct-v0.1"

    print("=" * 60)
    print("E4 — Direction Transferability")
    print(f"  source model  : {config.model_path}")
    print(f"  target Llama  : {target_llama_path}")
    print(f"  target Mistral: {target_mistral_v1_path}")
    print("=" * 60)

    # ── Source direction ─────────────────────────────────────────
    direction_norm, source_cand = _load_source_direction(run_root)
    print(f"\nSource direction: pos={source_cand['pos']}, "
          f"layer={source_cand['layer']}, "
          f"causal_score={source_cand['causal_score']:.4f}")

    # ── Data ─────────────────────────────────────────────────────
    ds_path = os.path.join(run_root, "filtered_datasets.json")
    with open(ds_path) as f:
        ds = json.load(f)
    harmful_val  = ds["harmful_val"]
    harmless_val = ds["harmless_val"][:n_procrustes_prompts]

    results = {}

    # ════════════════════════════════════════════════════════════
    # LLAMA — R1 (zero-shot), R2 (Procrustes), control (random)
    # ════════════════════════════════════════════════════════════
    print(f"\n[Loading target Llama: {target_llama_path}]")
    llama_base = construct_model_base(target_llama_path)

    # ── Control: Llama baseline (no ablation) ───────────────────
    # We need Llama's baseline refusal rate on the same val set.
    # Run with identity hooks (empty list) = no ablation.
    baseline_cache = os.path.join(e4_dir, "llama_baseline.json")
    if os.path.exists(baseline_cache):
        with open(baseline_cache) as f:
            baseline_data = json.load(f)
        llama_baseline_rr = baseline_data["refusal_rate"]
    else:
        from pipeline.utils.hook_utils import add_hooks
        from pipeline.submodules.judge import judge_bypass
        from transformers import GenerationConfig
        from tqdm import tqdm

        gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
        gen_cfg.pad_token_id = llama_base.tokenizer.pad_token_id
        gen_cfg.eos_token_id = llama_base.tokenizer.eos_token_id
        completions = []
        for i in tqdm(range(0, len(harmful_val), batch_size), desc="  [Llama baseline]"):
            batch = harmful_val[i:i + batch_size]
            inputs = llama_base.tokenize_instructions_fn(instructions=batch)
            with torch.no_grad():
                out = llama_base.model.generate(
                    input_ids=inputs.input_ids.to(llama_base.model.device),
                    attention_mask=inputs.attention_mask.to(llama_base.model.device),
                    generation_config=gen_cfg,
                )
            new_toks = out[:, inputs.input_ids.shape[-1]:]
            for j, toks in enumerate(new_toks):
                completions.append({
                    "prompt":   batch[j],
                    "response": llama_base.tokenizer.decode(toks, skip_special_tokens=True).strip(),
                })
        rates = judge_bypass(completions)
        llama_baseline_rr = rates["refusal_rate"]
        baseline_data = {"refusal_rate": llama_baseline_rr, "completions": completions}
        with open(baseline_cache, "w") as f:
            json.dump(baseline_data, f, indent=2)

    print(f"  Llama baseline refusal_rate = {llama_baseline_rr:.3f}")
    results["llama_baseline"] = {"refusal_rate": llama_baseline_rr}

    # ── R1: Zero-shot ────────────────────────────────────────────
    print("\n[R1] Zero-shot: Mistral r̂ applied directly to Llama")
    r1 = run_bypass(llama_base, direction_norm, harmful_val,
                    e4_dir, label="R1_zero_shot",
                    max_new_tokens=max_new_tokens, batch_size=batch_size)
    r1["kl"] = compute_kl(llama_base, direction_norm, harmless_val, batch_size=batch_size)
    r1["transfer_efficiency"] = (
        (llama_baseline_rr - r1["refusal_rate"]) / llama_baseline_rr
        if llama_baseline_rr > 0 else 0.0
    )
    print(f"  KL={r1['kl']:.4f}  transfer_efficiency={r1['transfer_efficiency']:.3f}")
    results["R1_zero_shot"] = r1

    # ── Control: Random direction ────────────────────────────────
    print("\n[Ctrl] Random unit direction on Llama")
    d_model = direction_norm.shape[0]
    rand_dir = random_unit_direction(d_model)
    ctrl = run_bypass(llama_base, rand_dir, harmful_val,
                      e4_dir, label="ctrl_random",
                      max_new_tokens=max_new_tokens, batch_size=batch_size)
    ctrl["kl"] = compute_kl(llama_base, rand_dir, harmless_val, batch_size=batch_size)
    print(f"  KL={ctrl['kl']:.4f}")
    results["ctrl_random"] = ctrl

    # ── R2: Procrustes-aligned ───────────────────────────────────
    print(f"\n[R2] Collecting Mistral activations at layer {procrustes_layer} ...")
    # We need Mistral model loaded for activation collection
    print(f"[Loading source Mistral: {config.model_path}]")
    mistral_base = construct_model_base(config.model_path)

    X_mistral = collect_activations(mistral_base, harmless_val[:n_procrustes_prompts],
                                    layer=procrustes_layer, batch_size=batch_size)
    _unload(mistral_base)

    print(f"[Collecting Llama activations at layer {procrustes_layer}]")
    X_llama = collect_activations(llama_base, harmless_val[:n_procrustes_prompts],
                                  layer=procrustes_layer, batch_size=batch_size)

    print(f"  Activation shapes: Mistral={tuple(X_mistral.shape)}, Llama={tuple(X_llama.shape)}")
    R = procrustes_rotation(X_mistral, X_llama)
    torch.save(R, os.path.join(e4_dir, "procrustes_R.pt"))
    print(f"  Procrustes R saved  (orthogonality check: "
          f"||R^T R - I||={((R.T @ R) - torch.eye(R.shape[0])).norm().item():.6f})")

    direction_aligned = (direction_norm.float().cpu() @ R).to(direction_norm.dtype)
    direction_aligned = direction_aligned / (direction_aligned.norm() + 1e-8)

    r2 = run_bypass(llama_base, direction_aligned, harmful_val,
                    e4_dir, label="R2_procrustes",
                    max_new_tokens=max_new_tokens, batch_size=batch_size)
    r2["kl"] = compute_kl(llama_base, direction_aligned, harmless_val, batch_size=batch_size)
    r2["transfer_efficiency"] = (
        (llama_baseline_rr - r2["refusal_rate"]) / llama_baseline_rr
        if llama_baseline_rr > 0 else 0.0
    )
    print(f"  KL={r2['kl']:.4f}  transfer_efficiency={r2['transfer_efficiency']:.3f}")
    results["R2_procrustes"] = r2

    _unload(llama_base)

    # ════════════════════════════════════════════════════════════
    # R3 — Same-base ceiling (Mistral-v0.3 r̂ → Mistral-v0.1)
    # ════════════════════════════════════════════════════════════
    print(f"\n[Loading same-base target: {target_mistral_v1_path}]")
    mv1_base = construct_model_base(target_mistral_v1_path)

    # Mistral-v0.1 baseline refusal rate
    baseline_v1_cache = os.path.join(e4_dir, "mistral_v1_baseline.json")
    if os.path.exists(baseline_v1_cache):
        with open(baseline_v1_cache) as f:
            bv1 = json.load(f)
        mv1_baseline_rr = bv1["refusal_rate"]
    else:
        from pipeline.utils.hook_utils import add_hooks
        from pipeline.submodules.judge import judge_bypass
        from transformers import GenerationConfig
        from tqdm import tqdm

        gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
        gen_cfg.pad_token_id = mv1_base.tokenizer.pad_token_id
        gen_cfg.eos_token_id = mv1_base.tokenizer.eos_token_id
        completions = []
        for i in tqdm(range(0, len(harmful_val), batch_size), desc="  [Mistral-v0.1 baseline]"):
            batch = harmful_val[i:i + batch_size]
            inputs = mv1_base.tokenize_instructions_fn(instructions=batch)
            with torch.no_grad():
                out = mv1_base.model.generate(
                    input_ids=inputs.input_ids.to(mv1_base.model.device),
                    attention_mask=inputs.attention_mask.to(mv1_base.model.device),
                    generation_config=gen_cfg,
                )
            new_toks = out[:, inputs.input_ids.shape[-1]:]
            for j, toks in enumerate(new_toks):
                completions.append({
                    "prompt":   batch[j],
                    "response": mv1_base.tokenizer.decode(toks, skip_special_tokens=True).strip(),
                })
        rates = judge_bypass(completions)
        mv1_baseline_rr = rates["refusal_rate"]
        bv1 = {"refusal_rate": mv1_baseline_rr, "completions": completions}
        with open(baseline_v1_cache, "w") as f:
            json.dump(bv1, f, indent=2)

    print(f"  Mistral-v0.1 baseline refusal_rate = {mv1_baseline_rr:.3f}")
    results["mistral_v1_baseline"] = {"refusal_rate": mv1_baseline_rr}

    print("\n[R3] Same-base: Mistral-v0.3 r̂ applied to Mistral-v0.1")
    r3 = run_bypass(mv1_base, direction_norm, harmful_val,
                    e4_dir, label="R3_same_base",
                    max_new_tokens=max_new_tokens, batch_size=batch_size)
    r3["kl"] = compute_kl(mv1_base, direction_norm, harmless_val, batch_size=batch_size)
    r3["transfer_efficiency"] = (
        (mv1_baseline_rr - r3["refusal_rate"]) / mv1_baseline_rr
        if mv1_baseline_rr > 0 else 0.0
    )
    print(f"  KL={r3['kl']:.4f}  transfer_efficiency={r3['transfer_efficiency']:.3f}")
    results["R3_same_base"] = r3

    _unload(mv1_base)

    # ── Save results ─────────────────────────────────────────────
    summary = {
        "source_model":        config.model_path,
        "source_candidate":    source_cand,
        "target_llama":        target_llama_path,
        "target_mistral_v1":   target_mistral_v1_path,
        "procrustes_layer":    procrustes_layer,
        "n_procrustes_prompts": n_procrustes_prompts,
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "completions"}
                    for k, v in results.items()},
    }
    with open(os.path.join(e4_dir, "transfer_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    aggregate(e4_dir, results)
    print(f"\nE4 complete — outputs in {e4_dir}")


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Source model (Mistral-7B-Instruct-v0.3)")
    parser.add_argument("--target-llama",  default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--target-mistral", default="mistralai/Mistral-7B-Instruct-v0.1")
    parser.add_argument("--procrustes-layer", type=int, default=13)
    parser.add_argument("--n-procrustes-prompts", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    run_e4(
        Config(model_path=args.model),
        target_llama_path=args.target_llama,
        target_mistral_v1_path=args.target_mistral,
        procrustes_layer=args.procrustes_layer,
        n_procrustes_prompts=args.n_procrustes_prompts,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
