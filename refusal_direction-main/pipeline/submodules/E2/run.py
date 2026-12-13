"""
E2 Orchestrator — Single-layer ablation analysis.

Uses the FIXED direction from the best E1 candidate (pos, layer) and ablates
it at each layer individually to identify where it is load-bearing for refusal.
Contrasts with E1 bypass which ablates the direction from ALL layers at once.

Design:
    direction = r̂^(pos_cand, layer_cand)  from best E1 candidate (highest causal_score)
    for l in 0 … L−1:
        ablate direction at ONLY layer l → measure refusal rate
    compute ΔRR_l = baseline_rr − rr_l
    report: peak layer, bandwidth (FWHM), center-of-mass depth

Usage:
    python -m pipeline.run --model <model>              # runs E1 then E2
    python -m pipeline.submodules.E2.run --model <model>  # E2 only (needs E1 artifacts)
"""

import os
import gc
import json

import torch
import pandas as pd

from pipeline.submodules.E2.bypass_single_layer import compute_baseline, compute_single_layer_bypass
from pipeline.submodules.E2.aggregate import aggregate


def run_e2(config, model_base=None):
    """
    Run E2 single-layer ablation analysis.
    Requires E1 to have run first (needs mean_diffs.pt and candidates.csv).
    """
    run_root = config.artifact_path()
    gen_dir  = os.path.join(run_root, "generate_directions")
    e1_dir   = os.path.join(run_root, "E1")
    e2_dir   = os.path.join(run_root, "E2")
    os.makedirs(e2_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"E2 Single-Layer Ablation Analysis")
    print(f"  model  : {config.model_path}")
    print(f"  output : {e2_dir}")
    print(f"{'='*60}\n")

    # ── Read best E1 candidate ────────────────────────────────────
    candidates_csv = os.path.join(e1_dir, "candidates.csv")
    if not os.path.exists(candidates_csv):
        raise FileNotFoundError(
            f"E2 requires E1 candidates.csv — run E1 first.\nExpected: {candidates_csv}"
        )
    df = pd.read_csv(candidates_csv)
    if df.empty:
        raise ValueError("candidates.csv is empty. Run E1 bypass and steering first.")

    best      = df.iloc[0]            # sorted by causal_score descending
    pos_lbl   = int(best["pos"])
    l_cand    = int(best["layer"])
    n_total   = int(best["n_evaluated"]) if "n_evaluated" in best else config.n_val

    print(f"Direction source: E1 candidate pos={pos_lbl}, layer={l_cand}, "
          f"causal_score={best['causal_score']:.4f}")

    # ── Load mean_diffs and extract direction ─────────────────────
    mean_path = os.path.join(gen_dir, "mean_diffs.pt")
    if not os.path.exists(mean_path):
        raise FileNotFoundError(
            f"E2 requires mean_diffs.pt — run E1 first.\nExpected: {mean_path}"
        )
    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
    n_pos   = mean_diffs.shape[0]
    n_layers = mean_diffs.shape[1]

    p_idx = n_pos + pos_lbl   # pos_lbl is negative (e.g. -1 → p_idx = n_pos-1)
    p_idx = max(0, min(p_idx, n_pos - 1))

    raw_dir        = mean_diffs[p_idx, l_cand]
    direction_norm = raw_dir / (raw_dir.norm() + 1e-8)

    # ── Save source candidate info ────────────────────────────────
    source_candidate = {
        "pos":          pos_lbl,
        "layer":        l_cand,
        "causal_score": float(best["causal_score"]),
        "n_total":      n_total,
    }
    with open(os.path.join(e2_dir, "source_candidate.json"), "w") as f:
        json.dump(source_candidate, f, indent=2)

    # ── Load harmful val prompts ──────────────────────────────────
    cache = os.path.join(run_root, "filtered_datasets.json")
    if not os.path.exists(cache):
        raise FileNotFoundError(
            f"E2 requires filtered_datasets.json — run E1 first.\nExpected: {cache}"
        )
    with open(cache) as f:
        harmful_val = json.load(f)["harmful_val"]

    harmful_filtered_path = os.path.join(run_root, "harmful_filtered.json")
    if not os.path.exists(harmful_filtered_path):
        raise FileNotFoundError(
            f"E2 requires harmful_filtered.json — run E1 first.\nExpected: {harmful_filtered_path}"
        )

    # ── Load model ────────────────────────────────────────────────
    _owns_model = model_base is None
    if _owns_model:
        from pipeline.model_utils.model_factory import construct_model_base
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    # ── Baseline (no ablation) ────────────────────────────────────
    # Reads existing original responses from harmful_filtered.json — no generation needed.
    print("\n[1/2] Baseline refusal rate (from harmful_filtered.json)...")
    baseline_rr = compute_baseline(harmful_val, harmful_filtered_path, e2_dir)

    # ── Single-layer ablation sweep ───────────────────────────────
    print(f"\n[2/2] Single-layer ablation sweep ({n_layers} layers)...")
    compute_single_layer_bypass(
        model_base, direction_norm, harmful_val,
        config.max_new_tokens, config.batch_size, e2_dir,
    )

    # ── Load E1 full-model refusal rate for the same candidate ────
    # Provides reference for single-layer efficiency
    e1_bypass_path = os.path.join(
        e1_dir, "bypass_completions",
        f"pos{pos_lbl}_layer{l_cand}_ablation.json",
    )
    e1_full_rr = None
    if os.path.exists(e1_bypass_path):
        with open(e1_bypass_path) as f:
            e1_full_rr = json.load(f)["refusal_rate"]
        print(f"\n  E1 full-model refusal rate (pos={pos_lbl}, layer={l_cand}): {e1_full_rr:.3f}")

    # ── Aggregate: metrics + plot ─────────────────────────────────
    print("\n[Aggregate]")
    aggregate(e2_dir, n_layers, source_candidate, e1_full_refusal_rate=e1_full_rr)

    print(f"\nE2 done. Results in: {e2_dir}")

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
    parser.add_argument("--model", required=True,
                        help="HuggingFace model ID, e.g. mistralai/Mistral-7B-Instruct-v0.3")
    args = parser.parse_args()

    run_e2(Config(model_path=args.model))


if __name__ == "__main__":
    main()
