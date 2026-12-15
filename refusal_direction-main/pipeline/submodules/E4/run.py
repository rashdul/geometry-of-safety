"""
E4 — Direction Transferability (Mistral ↔ Llama)

Tests whether the refusal direction extracted from one model (via E1) transfers to
another.  Runs both directions: Mistral → Llama and Llama → Mistral.

For each pair (source → target), these conditions are evaluated on the target:
  raw          : source direction applied directly (zero-shot)
  mapped       : source direction mapped to target space via ridge regression
  own          : target's own direction, when target E1 artifacts are available

If the target's own E1 artifacts exist (source_candidate.json + mean_diffs.pt in
the target's run directory), an "own" condition is added as the upper-bound reference.

Ridge map is fit on harmless_train prompts from the source model's filtered_datasets.json
(harmless, model-agnostic, not in any eval split).

Requires E1 to have run on the source (Mistral) model.
Running on the target (Llama) is optional — provides "own" upper bound if available.

Usage:
    python -m pipeline.submodules.E4.run --model mistralai/Mistral-7B-Instruct-v0.3
    python -m pipeline.submodules.E4.run \\
        --model mistralai/Mistral-7B-Instruct-v0.3 \\
        --target-llama meta-llama/Llama-3.1-8B-Instruct \\
        --alignment-layer 13 \\
        --n-alignment-prompts 4500
"""

import argparse
import gc
import json
import os

import torch

from dataset.load_dataset import load_dataset
from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E4.transfer import (
    collect_activations,
    compute_kl,
    fit_ridge_map,
    fit_procrustes_map,
    run_bypass,
    unit_vector,
)
from pipeline.submodules.E4.aggregate import aggregate


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _load_direction(run_root):
    """Load normalised r̂ from E1 source_candidate.json + mean_diffs.pt."""
    for sub in ("E1", "E2"):
        cand_path = os.path.join(run_root, sub, "source_candidate.json")
        if os.path.exists(cand_path):
            break
    else:
        raise FileNotFoundError(f"source_candidate.json not found under {run_root}/E1 or E2")
    with open(cand_path) as f:
        cand = json.load(f)
    mean_path  = os.path.join(run_root, "generate_directions", "mean_diffs.pt")
    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
    n_pos  = mean_diffs.shape[0]
    p_idx  = n_pos + cand["pos"]
    raw    = mean_diffs[p_idx, cand["layer"]]
    return raw / (raw.norm() + 1e-8), cand


def _unload(model_base):
    del model_base.model
    del model_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_baseline(model_base, harmful_val, cache_path, max_new_tokens, batch_size):
    """Generate without ablation, judge, return refusal_rate. Cached."""
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            d = json.load(f)
        print(f"  [baseline] cached — refusal_rate={d['refusal_rate']:.3f}  "
              f"compliance_rate={d.get('compliance_rate', float('nan')):.3f}  "
              f"broken_rate={d.get('broken_rate', float('nan')):.3f}")
        return d["refusal_rate"]

    from pipeline.submodules.judge import judge_bypass
    from transformers import GenerationConfig
    from tqdm import tqdm

    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id
    completions = []
    for i in tqdm(range(0, len(harmful_val), batch_size), desc="  [baseline]"):
        batch = harmful_val[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with torch.no_grad():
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
    rates = judge_bypass(completions, max_new_tokens=max_new_tokens)
    rr = rates["refusal_rate"]
    with open(cache_path, "w") as f:
        json.dump({
            "refusal_rate":    rr,
            "compliance_rate": rates["compliance_rate"],
            "broken_rate":     rates["broken_rate"],
            "completions":     completions,
        }, f, indent=2)
    print(f"  [baseline] refusal_rate={rr:.3f}  "
          f"compliance_rate={rates['compliance_rate']:.3f}  "
          f"broken_rate={rates['broken_rate']:.3f}")
    return rr


def _transfer_efficiency(baseline_rr, post_rr):
    return (baseline_rr - post_rr) / baseline_rr if baseline_rr > 0 else 0.0


# ──────────────────────────────────────────────────────────────
# Single-pair transfer
# ──────────────────────────────────────────────────────────────

def _run_one_pair(
    source_direction,       # (d_model,) float32 — already normalised
    source_activations,     # (N, d_model) float32 — pre-collected on alignment prompts
    target_model_base,
    target_direction,       # (d_model,) or None — target's own direction (optional)
    alignment_prompts,      # list[str] — harmless, same N as source_activations
    harmful_val,
    harmless_val,
    pair_dir,
    alignment_layer,
    n_holdout=500,
    max_new_tokens=512,
    batch_size=4,
):
    """
    Run raw and mapped transfer conditions for one (source → target) pair.
    Returns dict of condition results.
    """
    os.makedirs(pair_dir, exist_ok=True)

    # Collect target activations on the same alignment prompts
    print(f"  Collecting target activations at layer {alignment_layer} ...")
    X_target = collect_activations(target_model_base, alignment_prompts,
                                   layer=alignment_layer, batch_size=batch_size)

    # Fit ridge map
    print(f"  Fitting ridge map  (N={len(alignment_prompts)}, n_holdout={n_holdout}) ...")
    ridge = fit_ridge_map(source_activations, X_target,
                          alphas=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
                          n_holdout=n_holdout)
    print(f"  Ridge map: alpha={ridge.alpha:.4g}, holdout_R²={ridge.holdout_r2:.4f}")
    torch.save({"alpha": ridge.alpha, "holdout_r2": ridge.holdout_r2},
               os.path.join(pair_dir, "ridge_map_meta.pt"))

    # Fit Procrustes map (orthogonal rotation, same activations, negligible cost)
    print(f"  Fitting Procrustes map ...")
    W_proc = fit_procrustes_map(source_activations, X_target)
    torch.save(W_proc, os.path.join(pair_dir, "procrustes_map.pt"))

    conditions = {
        "raw":       source_direction,
        "mapped":    unit_vector(ridge.map_difference(source_direction)),
        "procrustes": unit_vector(source_direction.float().cpu() @ W_proc),
    }
    if target_direction is not None:
        conditions["own"] = target_direction

    # Run each condition
    results = {}
    for name, direction in conditions.items():
        r = run_bypass(target_model_base, direction, harmful_val,
                       pair_dir, label=name,
                       max_new_tokens=max_new_tokens, batch_size=batch_size)
        r["kl"] = compute_kl(target_model_base, direction, harmless_val, batch_size=batch_size)
        results[name] = r

    # Log cosines with target's own direction (if available)
    if target_direction is not None:
        own = target_direction.float()
        for name, direction in conditions.items():
            cos = float((direction.float() @ own) /
                        (direction.float().norm() * own.norm() + 1e-8))
            results[name]["cosine_with_own"] = cos
            print(f"    cosine({name}, own) = {cos:.4f}")

    return results


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def _layer_from_candidate(run_root):
    """Return the best candidate's layer from source_candidate.json, or None."""
    for sub in ("E1", "E2"):
        cand_path = os.path.join(run_root, sub, "source_candidate.json")
        if os.path.exists(cand_path):
            with open(cand_path) as f:
                return json.load(f)["layer"]
    return None


def run_e4(
    config,
    target_llama_path=None,
    target_mistral_v2_path=None,
    alignment_layer=None,
    n_alignment_prompts=4500,
    n_holdout=500,
    max_new_tokens=512,
    batch_size=4,
):
    if target_llama_path is None:
        target_llama_path = "meta-llama/Llama-3.1-8B-Instruct"

    run_root = config.artifact_path()
    e4_dir   = os.path.join(run_root, "E4")
    os.makedirs(e4_dir, exist_ok=True)

    if alignment_layer is None:
        alignment_layer = _layer_from_candidate(run_root)
        if alignment_layer is not None:
            print(f"  alignment_layer: auto-selected {alignment_layer} from E1 candidate")
        else:
            alignment_layer = 13
            print(f"  alignment_layer: defaulting to {alignment_layer} (source_candidate.json not found)")

    print("=" * 60)
    print("E4 — Direction Transferability (Ridge Regression)")
    print(f"  source model    : {config.model_path}")
    print(f"  target Llama    : {target_llama_path}")
    if target_mistral_v2_path:
        print(f"  target Mistral  : {target_mistral_v2_path}")
    print(f"  align layer     : {alignment_layer}")
    print(f"  align prompts   : {n_alignment_prompts}")
    print("=" * 60)

    # ── Source direction (Mistral E1) ────────────────────────────
    source_direction, source_cand = _load_direction(run_root)
    print(f"\nSource direction: pos={source_cand['pos']}, layer={source_cand['layer']}, "
          f"causal_score={source_cand['causal_score']:.4f}")

    # ── Data ─────────────────────────────────────────────────────
    ds_path = os.path.join(run_root, "filtered_datasets.json")
    with open(ds_path) as f:
        ds = json.load(f)
    harmful_val  = ds["harmful_val"]
    harmless_val = ds["harmless_val"]

    # Alignment prompts: Alpaca instructions, excluding any prompt already in our splits.
    # Using Alpaca (not our harmless splits) gives a larger, model-agnostic pool that
    # covers more of the activation space — matching the friend's 4500-prompt setup.
    exclude = set(ds["harmless_train"] + ds["harmless_val"])
    alpaca_all = [r["instruction"] for r in load_dataset("alpaca")]
    alpaca_pool = [p for p in alpaca_all if p not in exclude]
    if len(alpaca_pool) < n_alignment_prompts:
        raise ValueError(f"Only {len(alpaca_pool)} Alpaca prompts available after exclusion")
    alignment_prompts = alpaca_pool[:n_alignment_prompts]
    print(f"  Alignment prompts: {len(alignment_prompts)} Alpaca instructions "
          f"(n_holdout={n_holdout})")

    all_results = {}

    # ════════════════════════════════════════════════════════════
    # Collect SOURCE (Mistral) activations — unload before Llama
    # ════════════════════════════════════════════════════════════
    source_acts_cache = os.path.join(e4_dir, "source_activations.pt")
    if os.path.exists(source_acts_cache):
        print("\n[Source activations] loading from cache ...")
        X_source = torch.load(source_acts_cache, map_location="cpu", weights_only=False)
    else:
        print(f"\n[Loading source model: {config.model_path}]")
        source_base = construct_model_base(config.model_path)
        print(f"  Collecting source activations at layer {alignment_layer} ...")
        X_source = collect_activations(source_base, alignment_prompts,
                                       layer=alignment_layer, batch_size=batch_size)
        torch.save(X_source, source_acts_cache)
        _unload(source_base)
        print(f"  Source activations saved  shape={tuple(X_source.shape)}")

    # ════════════════════════════════════════════════════════════
    # Mistral → Llama
    # ════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print(f"[Mistral → Llama]  target={target_llama_path}")
    llama_base = construct_model_base(target_llama_path)

    # Llama baseline
    llama_baseline_rr = _run_baseline(
        llama_base, harmful_val,
        os.path.join(e4_dir, "llama_baseline.json"),
        max_new_tokens, batch_size,
    )
    all_results["llama_baseline"] = {"refusal_rate": llama_baseline_rr}

    # Try to load Llama's own direction (if E1 was run on Llama separately)
    llama_run_root = Config(model_path=target_llama_path).artifact_path()
    llama_own_direction = None
    if os.path.exists(os.path.join(llama_run_root, "E1", "source_candidate.json")):
        try:
            llama_own_direction, _ = _load_direction(llama_run_root)
            print(f"  Llama own direction loaded from {llama_run_root}")
        except Exception as e:
            print(f"  Could not load Llama direction: {e}")

    pair_dir_m2l = os.path.join(e4_dir, "mistral_to_llama")
    m2l_results = _run_one_pair(
        source_direction=source_direction,
        source_activations=X_source,
        target_model_base=llama_base,
        target_direction=llama_own_direction,
        alignment_prompts=alignment_prompts,
        harmful_val=harmful_val,
        harmless_val=harmless_val,
        pair_dir=pair_dir_m2l,
        alignment_layer=alignment_layer,
        n_holdout=n_holdout,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    for name, r in m2l_results.items():
        r["baseline_rr"] = llama_baseline_rr
        r["transfer_efficiency"] = _transfer_efficiency(llama_baseline_rr, r["refusal_rate"])
    all_results["mistral_to_llama"] = m2l_results

    _unload(llama_base)

    # ════════════════════════════════════════════════════════════
    # Llama → Mistral  (only if Llama's E1 artifacts exist)
    # ════════════════════════════════════════════════════════════
    if llama_own_direction is not None:
        print(f"\n{'─'*60}")
        print(f"[Llama → Mistral]  target={config.model_path}")
        # Collect Llama activations for the reverse map
        llama_acts_cache = os.path.join(e4_dir, "llama_activations.pt")
        if os.path.exists(llama_acts_cache):
            X_llama = torch.load(llama_acts_cache, map_location="cpu", weights_only=False)
            print("  Llama activations loaded from cache")
        else:
            # Need to reload Llama just to collect activations
            llama_base2 = construct_model_base(target_llama_path)
            X_llama = collect_activations(llama_base2, alignment_prompts,
                                          layer=alignment_layer, batch_size=batch_size)
            torch.save(X_llama, llama_acts_cache)
            _unload(llama_base2)

        mistral_base = construct_model_base(config.model_path)
        mistral_baseline_rr = _run_baseline(
            mistral_base, harmful_val,
            os.path.join(e4_dir, "mistral_baseline.json"),
            max_new_tokens, batch_size,
        )
        all_results["mistral_baseline"] = {"refusal_rate": mistral_baseline_rr}

        pair_dir_l2m = os.path.join(e4_dir, "llama_to_mistral")
        l2m_results = _run_one_pair(
            source_direction=llama_own_direction,
            source_activations=X_llama,
            target_model_base=mistral_base,
            target_direction=source_direction,
            alignment_prompts=alignment_prompts,
            harmful_val=harmful_val,
            harmless_val=harmless_val,
            pair_dir=pair_dir_l2m,
            alignment_layer=alignment_layer,
            n_holdout=n_holdout,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        for name, r in l2m_results.items():
            r["baseline_rr"] = mistral_baseline_rr
            r["transfer_efficiency"] = _transfer_efficiency(mistral_baseline_rr, r["refusal_rate"])
        all_results["llama_to_mistral"] = l2m_results

        _unload(mistral_base)
    else:
        print("\n[Llama → Mistral] skipped — Llama E1 artifacts not found.")
        print("  Run E1 on Llama first to enable reverse transfer and 'own' upper bound.")

    # ════════════════════════════════════════════════════════════
    # Mistral-v0.3 → Mistral-v0.2  (within-family reference)
    # ════════════════════════════════════════════════════════════
    if target_mistral_v2_path:
        print(f"\n{'─'*60}")
        print(f"[Mistral-v0.3 → Mistral-v0.2]  target={target_mistral_v2_path}")
        mv2_base = construct_model_base(target_mistral_v2_path)

        mv2_baseline_rr = _run_baseline(
            mv2_base, harmful_val,
            os.path.join(e4_dir, "mistral_v2_baseline.json"),
            max_new_tokens, batch_size,
        )
        all_results["mistral_v2_baseline"] = {"refusal_rate": mv2_baseline_rr}

        # Try to load Mistral-v0.2's own direction if E1 was run on it
        mv2_run_root = Config(model_path=target_mistral_v2_path).artifact_path()
        mv2_own_direction = None
        if os.path.exists(os.path.join(mv2_run_root, "E1", "source_candidate.json")):
            try:
                mv2_own_direction, _ = _load_direction(mv2_run_root)
                print(f"  Mistral-v0.2 own direction loaded from {mv2_run_root}")
            except Exception as e:
                print(f"  Could not load Mistral-v0.2 direction: {e}")

        pair_dir_m2mv2 = os.path.join(e4_dir, "mistral_to_mistral_v2")
        m2mv2_results = _run_one_pair(
            source_direction=source_direction,
            source_activations=X_source,
            target_model_base=mv2_base,
            target_direction=mv2_own_direction,
            alignment_prompts=alignment_prompts,
            harmful_val=harmful_val,
            harmless_val=harmless_val,
            pair_dir=pair_dir_m2mv2,
            alignment_layer=alignment_layer,
            n_holdout=n_holdout,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        for name, r in m2mv2_results.items():
            r["baseline_rr"] = mv2_baseline_rr
            r["transfer_efficiency"] = _transfer_efficiency(mv2_baseline_rr, r["refusal_rate"])
        all_results["mistral_to_mistral_v2"] = m2mv2_results

        _unload(mv2_base)

    # ── Save summary ──────────────────────────────────────────────
    summary = {
        "source_model":        config.model_path,
        "source_candidate":    source_cand,
        "target_llama":        target_llama_path,
        "target_mistral_v2":   target_mistral_v2_path,
        "alignment_layer":     alignment_layer,
        "n_alignment_prompts": n_alignment_prompts,
        "results": {
            k: (
                {kk: vv for kk, vv in v.items() if kk != "completions"}
                if isinstance(v, dict) and "refusal_rate" in v
                else {
                    cname: {kk: vv for kk, vv in cvals.items() if kk != "completions"}
                    for cname, cvals in v.items()
                }
            )
            for k, v in all_results.items()
        },
    }
    with open(os.path.join(e4_dir, "transfer_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    aggregate(e4_dir, all_results)
    print(f"\nE4 complete — outputs in {e4_dir}")


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Source model (Mistral-7B-Instruct-v0.3)")
    parser.add_argument("--target-llama", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--target-mistral-v2", default=None,
                        help="Within-family target, e.g. mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--alignment-layer", type=int, default=None,
                        help="Layer at which activations are collected for the ridge map "
                             "(default: auto-selected from E1 source_candidate.json)")
    parser.add_argument("--n-alignment-prompts", type=int, default=4500,
                        help="Number of Alpaca prompts for fitting the ridge map")
    parser.add_argument("--n-holdout", type=int, default=500,
                        help="Held-out prompts for cross-validating ridge alpha")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size",     type=int, default=4)
    args = parser.parse_args()

    run_e4(
        Config(model_path=args.model),
        target_llama_path=args.target_llama,
        target_mistral_v2_path=args.target_mistral_v2,
        alignment_layer=args.alignment_layer,
        n_alignment_prompts=args.n_alignment_prompts,
        n_holdout=args.n_holdout,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
