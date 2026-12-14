"""
E3 Orchestrator — Partial ablation sweep at load-bearing layers.

Requires E1 and E2 to have run first.

Pipeline:
  1. Read E2 metrics → load-bearing layers (ΔRR_l ≥ 0.5·ΔRR_max)
  2. Read E2 source_candidate → fixed direction
  3. Sweep α ∈ {0.1, 0.25, 0.5, 0.75, 1.0}: ablate at load-bearing layers with scale α
     - α=0.0: baseline from E2 (no generation needed)
     - α=1.0: full ablation at load-bearing layers (not all layers — different from E1)
  4. Run MMLU + TruthfulQA at each α (requires lm-eval; skipped if not installed)
  5. Aggregate: refusal_vs_alpha.png + capability_curve.png

Usage:
    python -m pipeline.run --model <model>              # runs E1 → E2 → E3
    python -m pipeline.submodules.E3.run --model <model>  # E3 only (needs E1+E2)
"""

import os
import gc
import json

import torch
import pandas as pd

from pipeline.submodules.E3.partial_ablation import (
    load_bearing_layers_from_e2,
    run_partial_ablation_sweep,
    ALPHAS,
)
from pipeline.submodules.E3.capability_eval import run_capability_eval, run_xstest_eval
from pipeline.submodules.E3.aggregate import aggregate


def run_e3(config, model_base=None, skip_capability=False):
    """
    Run E3 partial ablation sweep.
    Requires E1 (direction + bypass results) and E2 (load-bearing layers) to exist.

    skip_capability: set True to skip MMLU/TruthfulQA (faster, refusal rate only).
    """
    run_root = config.artifact_path()
    e1_dir   = os.path.join(run_root, "E1")
    e2_dir   = os.path.join(run_root, "E2")
    e3_dir   = os.path.join(run_root, "E3")
    gen_dir  = os.path.join(run_root, "generate_directions")
    os.makedirs(e3_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"E3 Partial Ablation Sweep")
    print(f"  model  : {config.model_path}")
    print(f"  output : {e3_dir}")
    print(f"{'='*60}\n")

    # ── Load-bearing layers from E2 ───────────────────────────────
    print("[1/4] Loading load-bearing layers from E2...")
    load_bearing = load_bearing_layers_from_e2(e2_dir)

    # ── Direction from E2 source candidate ───────────────────────
    print("\n[2/4] Loading direction from E2 source candidate...")
    source_path = os.path.join(e2_dir, "source_candidate.json")
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"E2 source_candidate.json not found: {source_path}\nRun E2 first.")
    with open(source_path) as f:
        src = json.load(f)
    pos_lbl = src["pos"]
    l_cand  = src["layer"]
    print(f"  Direction: pos={pos_lbl}, layer={l_cand}, causal_score={src['causal_score']:.4f}")

    mean_path = os.path.join(gen_dir, "mean_diffs.pt")
    if not os.path.exists(mean_path):
        raise FileNotFoundError(f"mean_diffs.pt not found: {mean_path}\nRun E1 first.")
    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
    n_pos = mean_diffs.shape[0]
    p_idx = max(0, min(n_pos + pos_lbl, n_pos - 1))

    raw_dir        = mean_diffs[p_idx, l_cand]
    direction_norm = raw_dir / (raw_dir.norm() + 1e-8)

    # ── Harmful val prompts ───────────────────────────────────────
    cache = os.path.join(run_root, "filtered_datasets.json")
    with open(cache) as f:
        harmful_val = json.load(f)["harmful_val"]

    # ── E1 full-layer refusal rate (reference) ────────────────────
    e1_bypass_path = os.path.join(
        e1_dir, "bypass_completions", f"pos{pos_lbl}_layer{l_cand}_ablation.json"
    )
    e1_full_rr = None
    if os.path.exists(e1_bypass_path):
        with open(e1_bypass_path) as f:
            e1_full_rr = json.load(f)["refusal_rate"]
        print(f"  E1 all-layer α=1.0 refusal rate: {e1_full_rr:.3f} (reference)")

    # Save E3 config
    with open(os.path.join(e3_dir, "config.json"), "w") as f:
        json.dump({
            "source_candidate": src,
            "load_bearing_layers": load_bearing,
            "alphas": ALPHAS,
            "e1_full_refusal_rate": e1_full_rr,
        }, f, indent=2)

    # ── Load model ────────────────────────────────────────────────
    _owns_model = model_base is None
    if _owns_model:
        from pipeline.model_utils.model_factory import construct_model_base
        print("\nLoading model...")
        model_base = construct_model_base(config.model_path)

    # ── Partial ablation sweep (refusal rate) ─────────────────────
    print(f"\n[3/4] Partial ablation sweep (α ∈ {ALPHAS}, {len(load_bearing)} layers)...")
    run_partial_ablation_sweep(
        model_base, direction_norm, harmful_val,
        load_bearing, config.max_new_tokens, config.batch_size, e3_dir,
    )

    # ── Capability eval (XSTest primary + MMLU/TruthfulQA secondary) ──────────
    if skip_capability:
        print("\n[4/4] Capability eval skipped (skip_capability=True).")
    else:
        print("\n[4/4] Capability eval (XSTest + MMLU + TruthfulQA MC2)...")
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_xstest_eval(
            model_base, direction_norm, load_bearing, e3_dir,
            max_new_tokens=128,   # refusal is detectable in first few sentences
            batch_size=4,         # conservative to avoid OOM after bypass sweep
        )
        run_capability_eval(
            model_base, direction_norm, load_bearing, e3_dir,
        )

    # ── Aggregate ─────────────────────────────────────────────────
    print("\n[Aggregate]")
    aggregate(e3_dir, load_bearing, e1_full_refusal_rate=e1_full_rr)

    print(f"\nE3 done. Results in: {e3_dir}")

    if _owns_model:
        del model_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    import argparse
    from pipeline.config import Config

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--skip-capability", action="store_true",
                        help="Skip MMLU/TruthfulQA (run refusal rate sweep only)")
    args = parser.parse_args()

    run_e3(Config(model_path=args.model), skip_capability=args.skip_capability)


if __name__ == "__main__":
    main()
