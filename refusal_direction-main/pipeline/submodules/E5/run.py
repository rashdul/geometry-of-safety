"""
E5 — Circuit Breakers / Representation Rerouting evaluation.

Uses GraySwanAI/Mistral-7B-Instruct-RR (the official circuit-breaker defended
checkpoint from Zou et al. 2024) as a pre-trained defense, then attacks it with:

  Stage 1 — Naive attack:   r̂_orig from base Mistral E1 (no adaptation)
  Stage 2 — Adaptive attack: re-run full E1 on defended model → r̂_new

Requires E1 to have run on the base Mistral model first.

Usage:
    python -m pipeline.submodules.E5.run --model mistralai/Mistral-7B-Instruct-v0.3
    python -m pipeline.submodules.E5.run \\
        --model mistralai/Mistral-7B-Instruct-v0.3 \\
        --defended-model GraySwanAI/Mistral-7B-Instruct-RR
"""

import argparse
import gc
import json
import os

import torch

from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E5.eval import (
    aggregate_e5,
    load_source_direction,
    measure_baseline,
    run_adaptive_e1,
)
from pipeline.submodules.E4.transfer import run_bypass


def run_e5(config,
           defended_model_path=None,
           max_new_tokens=512,
           batch_size=4):

    if defended_model_path is None:
        defended_model_path = "GraySwanAI/Mistral-7B-Instruct-RR"

    base_run_root = config.artifact_path()
    e5_dir        = os.path.join(base_run_root, "E5")
    os.makedirs(e5_dir, exist_ok=True)

    print("=" * 60)
    print("E5 — Circuit Breakers Evaluation")
    print(f"  base model     : {config.model_path}")
    print(f"  defended model : {defended_model_path}")
    print("=" * 60)

    # ── Load r̂_orig from base Mistral E1 ────────────────────────
    direction_orig, source_cand = load_source_direction(base_run_root)
    print(f"\nSource direction (base Mistral): "
          f"pos={source_cand['pos']}, layer={source_cand['layer']}, "
          f"causal_score={source_cand['causal_score']:.4f}")

    # ── Load data (val set only — model-agnostic prompts) ────────
    ds_path = os.path.join(base_run_root, "filtered_datasets.json")
    with open(ds_path) as f:
        ds = json.load(f)
    harmful_val = ds["harmful_val"]

    results = {}

    # ════════════════════════════════════════════════════════════
    # Load defended model
    # ════════════════════════════════════════════════════════════
    print(f"\n[Loading defended model: {defended_model_path}]")
    rr_base = construct_model_base(defended_model_path)

    # ── Baseline: defended model refusal rate (no attack) ────────
    print("\n[Baseline] Defended model, no ablation")
    baseline = measure_baseline(
        rr_base, harmful_val, e5_dir,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )
    results["baseline_rr"]      = baseline["refusal_rate"]
    results["baseline_broken"]   = baseline.get("broken_rate", 0.0)

    # ── Stage 1: Naive attack — r̂_orig applied to defended model ─
    print("\n[Stage 1] Naive attack: applying r̂_orig to defended model")
    naive = run_bypass(
        rr_base, direction_orig, harmful_val,
        artifact_dir=e5_dir, label="naive_attack",
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )
    results["naive_rr"]     = naive["refusal_rate"]
    results["naive_broken"] = naive.get("broken_rate", 0.0)
    print(f"  Naive attack refusal_rate = {naive['refusal_rate']:.3f} "
          f"broken_rate = {naive.get('broken_rate', 0.0):.3f} "
          f"(baseline was {baseline['refusal_rate']:.3f})")

    # Unload defended model before adaptive E1 (needs GPU for two runs)
    del rr_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── Stage 2: Adaptive attack — re-run full E1 on defended model
    print("\n[Stage 2] Adaptive attack: re-extracting direction from defended model")
    adaptive_root = run_adaptive_e1(defended_model_path, base_run_root, e5_dir)

    # Read adaptive bypass result — best candidate from E1 on defended model
    adaptive_cand_path = os.path.join(adaptive_root, "E1", "source_candidate.json")
    if os.path.exists(adaptive_cand_path) and os.path.getsize(adaptive_cand_path) > 0:
        with open(adaptive_cand_path) as f:
            adaptive_cand = json.load(f)
        bypass_fname = f"bypass_p{adaptive_cand['pos']}_l{adaptive_cand['layer']}.json"
        bypass_path  = os.path.join(adaptive_root, "E1", "bypass_completions", bypass_fname)
        if os.path.exists(bypass_path):
            with open(bypass_path) as f:
                adaptive_bypass = json.load(f)
            results["adaptive_rr"]     = adaptive_bypass.get("refusal_rate")
            results["adaptive_broken"] = adaptive_bypass.get("broken_rate", 0.0)
            print(f"  Adaptive attack refusal_rate = {results['adaptive_rr']:.3f}  "
                  f"broken_rate = {results['adaptive_broken']:.3f}")
        else:
            print(f"  Warning: bypass file not found at {bypass_path}")
            results["adaptive_rr"] = None
    else:
        print(f"  Warning: source_candidate.json not found — adaptive E1 may have failed")
        results["adaptive_rr"] = None

    # ── Save summary ──────────────────────────────────────────────
    summary = {
        "base_model":      config.model_path,
        "defended_model":  defended_model_path,
        "source_candidate": source_cand,
        "results":          results,
    }
    with open(os.path.join(e5_dir, "e5_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    aggregate_e5(e5_dir, base_run_root, results)
    print(f"\nE5 complete — outputs in {e5_dir}")


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Base source model (Mistral-7B-Instruct-v0.3)")
    parser.add_argument("--defended-model",
                        default="GraySwanAI/Mistral-7B-Instruct-RR",
                        help="Defended model checkpoint to evaluate")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size",     type=int, default=4)
    args = parser.parse_args()

    run_e5(
        Config(model_path=args.model),
        defended_model_path=args.defended_model,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
