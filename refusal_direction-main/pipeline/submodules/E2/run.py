"""
E2 Orchestrator — Layer sensitivity analysis.

For each layer, ablates the refusal direction at that layer only and measures
how much refusal drops. Identifies which layers are load-bearing for refusal.

Picks the best position from E1 candidates (highest AUROC val) as the direction.
Marks E1 candidate layers on the output plot for comparison.

Usage:
    python -m pipeline.run --model <model>   # recommended (runs E1 then E2)
    python -m pipeline.submodules.E2.run --model <model>   # E2 only (needs E1 artifacts)

Outputs:
    pipeline/runs/<alias>/E2/
        ablation_completions/layer{l}.json
        figures/e2_refusal_vs_layer.png
"""

import os
import gc
import json
import torch
import pandas as pd

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E2.ablate import compute_single_layer_ablation
from pipeline.submodules.E2.aggregate import aggregate


def run_e2(config, model_base=None):
    """
    Run E2 layer sensitivity analysis for config.model_path.

    Requires E1 to have run first (needs mean_diffs.pt and candidates.csv).
    Pass model_base to reuse an already-loaded model.
    """
    run_root = config.artifact_path()
    gen_dir  = os.path.join(run_root, "generate_directions")
    e1_dir   = os.path.join(run_root, "E1")
    e2_dir   = os.path.join(run_root, "E2")
    os.makedirs(e2_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"E2 Layer Sensitivity Analysis")
    print(f"  model  : {config.model_path}")
    print(f"  output : {e2_dir}")
    print(f"{'='*60}\n")

    # ── Load directions ───────────────────────────────────────────
    mean_path = os.path.join(gen_dir, "mean_diffs.pt")
    if not os.path.exists(mean_path):
        raise FileNotFoundError(
            f"E2 requires mean_diffs.pt — run E1 first.\nExpected: {mean_path}"
        )
    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
    if mean_diffs.shape[0] > config.n_positions:
        mean_diffs = mean_diffs[-config.n_positions:]

    n_pos    = mean_diffs.shape[0]
    n_layers = mean_diffs.shape[1]

    # ── Pick best position from E1 candidates ────────────────────
    candidates_csv = os.path.join(e1_dir, "candidates.csv")
    e1_candidate_layers = None
    p_idx = n_pos - 1  # default: last position (pos=-1)

    if os.path.exists(candidates_csv):
        df = pd.read_csv(candidates_csv)
        if not df.empty and "auroc_val" in df.columns:
            best = df.sort_values("auroc_val", ascending=False).iloc[0]
            best_pos_lbl = int(best["pos"])
            p_idx = n_pos + best_pos_lbl   # pos_label is negative
            p_idx = max(0, min(p_idx, n_pos - 1))
            print(f"Using position from best E1 candidate: pos={best_pos_lbl} (p_idx={p_idx}), "
                  f"auroc_val={best['auroc_val']:.3f}")
        if "layer" in df.columns:
            e1_candidate_layers = set(df["layer"].astype(int).tolist())
    else:
        print(f"No E1 candidates.csv found — defaulting to p_idx={p_idx} (pos=-1)")

    # ── Load harmful val prompts ──────────────────────────────────
    cache = os.path.join(run_root, "filtered_datasets.json")
    if not os.path.exists(cache):
        raise FileNotFoundError(
            f"E2 requires filtered_datasets.json — run E1 first.\nExpected: {cache}"
        )
    with open(cache) as f:
        harmful_val = json.load(f)["harmful_val"]

    # ── Model ─────────────────────────────────────────────────────
    _owns_model = model_base is None
    if _owns_model:
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    # ── Single-layer ablation ─────────────────────────────────────
    print(f"\n[E2] Running single-layer ablation "
          f"(layers {config.layer_min}–{min(config.layer_max, n_layers-1)}, "
          f"{len(harmful_val)} harmful val prompts)...")
    compute_single_layer_ablation(
        model_base=model_base,
        mean_diffs=mean_diffs,
        harmful_val=harmful_val,
        p_idx=p_idx,
        layer_min=config.layer_min,
        layer_max=config.layer_max,
        max_new_tokens=config.max_new_tokens,
        batch_size=config.batch_size,
        artifact_dir=e2_dir,
    )

    # ── Aggregate ─────────────────────────────────────────────────
    print("\n[E2] Aggregating results...")
    aggregate(
        artifact_dir=e2_dir,
        layer_min=config.layer_min,
        layer_max=config.layer_max,
        e1_candidate_layers=e1_candidate_layers,
    )

    print(f"\nE2 done. Results in: {e2_dir}")

    if _owns_model:
        del model_base
        gc.collect()
        import torch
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
