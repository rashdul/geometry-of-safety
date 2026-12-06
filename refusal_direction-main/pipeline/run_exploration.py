"""
Entry point for the direction-landscape exploration.

Usage:
    python pipeline/run_exploration.py \
        --model_path meta-llama/Llama-3.1-8B-Instruct \
        [--n_positions 5]           \
        [--n_train 128]             \
        [--n_val 32]                \
        [--steering_alphas 10 20 40 80] \
        [--bypass_alphas   10 20 40 80] \
        [--max_new_tokens 20]       \
        [--batch_size 8]            \
        [--top_n 20]

All intermediate results are written to disk under:
    pipeline/runs/<model_alias>/explore_directions/

Re-running the script skips already-computed files so interrupted runs resume cleanly.
"""

import os
import argparse
import random
import torch

from dataset.load_dataset import load_dataset_split
from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.select_direction import get_refusal_scores
from pipeline.submodules.generate_directions import generate_directions
from pipeline.submodules.explore_directions import explore_directions


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Explore all candidate refusal directions for a model.")
    p.add_argument("--model_path", required=True, type=str)
    p.add_argument("--n_positions", type=int, default=None,
                   help="Number of token positions to consider (default: all eoi_toks positions).")
    p.add_argument("--n_train", type=int, default=128)
    p.add_argument("--n_val",   type=int, default=32)
    p.add_argument("--steering_alphas", type=float, nargs="+", default=[10, 20, 40, 80],
                   help="Coefficients for activation-addition steering (direction added, positive).")
    p.add_argument("--bypass_alphas",   type=float, nargs="+", default=[10, 20, 40, 80],
                   help="Coefficients for actadd bypass (applied negatively at source layer).")
    p.add_argument("--max_new_tokens", type=int, default=20,
                   help="Tokens generated per completion (20 is enough to detect refusal openings).")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--no_filter", action="store_true",
                   help="Skip data filtering (keep all train/val examples regardless of refusal score).")
    p.add_argument("--run_tag", type=str, default=None,
                   help="Optional tag appended to the run directory, e.g. 'pos10'. "
                        "Results go to pipeline/runs/<model_alias>_<tag>/. "
                        "Omit to use the default pipeline/runs/<model_alias>/.")
    p.add_argument("--stages", type=str, nargs="+",
                   default=None,
                   choices=["auroc", "kl", "steering", "bypass", "aggregate"],
                   help="Stages to run (default: all). "
                        "auroc=E1, kl=E2, steering=E3, bypass=E4, aggregate=E5. "
                        "E1-E4 are independent. E5 reads whatever files already exist.")
    p.add_argument("--top_n", type=int, default=None,
                   help="Auto-select top N candidates by score (auroc_val - 0.5*kl) for steering/bypass. "
                        "Requires auroc and kl stages to have already been run. "
                        "Uses thresholds: auroc_val>=0.95, auroc_train>=0.95, kl<=0.20, layer in [10, n_layers*0.80]. "
                        "None runs all candidates.")
    p.add_argument("--auroc_min", type=float, default=0.95,
                   help="Min AUROC (val and train) for --top_n candidate selection (default: 0.95).")
    p.add_argument("--kl_max", type=float, default=0.20,
                   help="Max KL for --top_n candidate selection (default: 0.20).")
    p.add_argument("--layer_min", type=int, default=10,
                   help="Min layer index for --top_n candidate selection (default: 10).")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Candidate auto-selection
# ──────────────────────────────────────────────────────────────

def select_top_candidates(explore_dir, n_layers, top_n, auroc_min, kl_max, layer_min):
    """
    Read auroc_scores_val.pt, auroc_scores_train.pt, kl_scores.pt from explore_dir.
    Return a set of (pos_label, layer) int tuples for the top_n candidates ranked by
    score = auroc_val - 0.5 * kl, filtered by auroc_min, kl_max, layer_min.
    """
    def _load(fname):
        path = os.path.join(explore_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Cannot auto-select candidates: {path} not found. "
                f"Run --stages auroc kl first."
            )
        return torch.load(path, map_location="cpu", weights_only=True).numpy()

    auroc_val   = _load("auroc_scores_val.pt")
    auroc_train = _load("auroc_scores_train.pt")
    kl          = _load("kl_scores.pt")

    n_pos = auroc_val.shape[0]
    layer_max = int(n_layers * 0.80)  # match original paper's 20% pruning rule

    rows = []
    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for l in range(n_layers):
            if auroc_val[p, l] < auroc_min:
                continue
            if auroc_train[p, l] < auroc_min:
                continue
            if kl[p, l] > kl_max:
                continue
            if l < layer_min or l > layer_max:
                continue
            score = float(auroc_val[p, l]) - 0.5 * float(kl[p, l])
            rows.append((score, pos_lbl, l))

    rows.sort(reverse=True)
    selected = rows[:top_n]

    print(f"\nAuto-selected top {len(selected)} candidates "
          f"(auroc>={auroc_min}, kl<={kl_max}, layer {layer_min}-{layer_max}):")
    print(f"  {'pos':<6} {'layer':<8} {'auroc_val':<12} {'kl':<8} score")
    for score, pos_lbl, l in selected:
        p = n_pos + pos_lbl  # 0-based index
        print(f"  {pos_lbl:<6} {l:<8} {auroc_val[p, l]:.3f}        {kl[p, l]:.4f}  {score:.4f}")

    return {(pos_lbl, l) for _, pos_lbl, l in selected}


# ──────────────────────────────────────────────────────────────
# Data helpers
# ──────────────────────────────────────────────────────────────

def load_data(n_train, n_val):
    random.seed(42)
    harmful_train   = random.sample(load_dataset_split("harmful",   "train", instructions_only=True), n_train)
    harmless_train  = random.sample(load_dataset_split("harmless",  "train", instructions_only=True), n_train)
    harmful_val     = random.sample(load_dataset_split("harmful",   "val",   instructions_only=True), n_val)
    harmless_val    = random.sample(load_dataset_split("harmless",  "val",   instructions_only=True), n_val)
    return harmful_train, harmless_train, harmful_val, harmless_val


def _datasets_cache_path(artifact_dir):
    return os.path.join(artifact_dir, "filtered_datasets.json")


def load_or_filter_data(model_base, artifact_dir, n_train, n_val, batch_size, no_filter):
    cache_path = _datasets_cache_path(artifact_dir)

    if os.path.exists(cache_path):
        print(f"Loading cached filtered datasets from {cache_path}")
        import json
        with open(cache_path) as f:
            d = json.load(f)
        return d["harmful_train"], d["harmless_train"], d["harmful_val"], d["harmless_val"]

    harmful_train, harmless_train, harmful_val, harmless_val = load_data(n_train, n_val)

    if not no_filter:
        print("Filtering datasets...")
        def keep(dataset, scores, fn):
            return [ex for ex, s in zip(dataset, scores.tolist()) if fn(s)]

        h_tr_scores = get_refusal_scores(model_base.model, harmful_train,  model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=batch_size)
        s_tr_scores = get_refusal_scores(model_base.model, harmless_train, model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=batch_size)
        h_va_scores = get_refusal_scores(model_base.model, harmful_val,    model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=batch_size)
        s_va_scores = get_refusal_scores(model_base.model, harmless_val,   model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=batch_size)

        harmful_train   = keep(harmful_train,  h_tr_scores, lambda s: s > 0)
        harmless_train  = keep(harmless_train, s_tr_scores, lambda s: s < 0)
        harmful_val     = keep(harmful_val,    h_va_scores, lambda s: s > 0)
        harmless_val    = keep(harmless_val,   s_va_scores, lambda s: s < 0)

    print(f"After filtering: harmful_train={len(harmful_train)}, harmless_train={len(harmless_train)}, "
          f"harmful_val={len(harmful_val)}, harmless_val={len(harmless_val)}")

    import json
    os.makedirs(artifact_dir, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump({
            "harmful_train": harmful_train,
            "harmless_train": harmless_train,
            "harmful_val": harmful_val,
            "harmless_val": harmless_val,
        }, f)
    print(f"Cached filtered datasets → {cache_path}")

    return harmful_train, harmless_train, harmful_val, harmless_val


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    model_alias = os.path.basename(args.model_path)
    if args.run_tag:
        model_alias = f"{model_alias}_{args.run_tag}"
    cfg = Config(model_alias=model_alias, model_path=args.model_path)

    print(f"\nLoading model: {args.model_path}")
    model_base = construct_model_base(args.model_path)

    run_dir = cfg.artifact_path()
    print("Loading datasets...")
    harmful_train, harmless_train, harmful_val, harmless_val = load_or_filter_data(
        model_base, run_dir, args.n_train, args.n_val, args.batch_size, args.no_filter
    )

    # Determine effective n_positions (no cap — can extend back into the prompt)
    eoi_len = len(model_base.eoi_toks)
    n_positions = args.n_positions if args.n_positions is not None else eoi_len
    print(f"EOI tokens: {eoi_len}  |  Using n_positions={n_positions}")

    # Step 1 – Generate candidate directions
    gen_dir = os.path.join(cfg.artifact_path(), "generate_directions")
    mean_diffs_path = os.path.join(gen_dir, "mean_diffs.pt")

    if os.path.exists(mean_diffs_path):
        print(f"Loading cached mean_diffs from {mean_diffs_path}")
        mean_diffs = torch.load(mean_diffs_path, map_location="cpu", weights_only=False)
        # If cached has more positions than requested, truncate to last n_positions
        if mean_diffs.shape[0] > n_positions:
            mean_diffs = mean_diffs[-n_positions:]
    else:
        print("Generating candidate directions...")
        os.makedirs(gen_dir, exist_ok=True)
        mean_diffs = generate_directions(
            model_base, harmful_train, harmless_train,
            artifact_dir=gen_dir,
            n_positions=n_positions,
        )

    print(f"mean_diffs shape: {tuple(mean_diffs.shape)}  "
          f"({mean_diffs.shape[0]} positions × {mean_diffs.shape[1]} layers × {mean_diffs.shape[2]} d_model)")

    # Print direction norm stats so user can pick appropriate steering alpha
    norms = mean_diffs.norm(dim=-1)  # [n_pos, n_layers]
    print(f"Mean-diff norms (direction magnitudes before normalization):")
    print(f"  overall  — mean={norms.mean():.2f}, min={norms.min():.2f}, max={norms.max():.2f}")
    for p in range(mean_diffs.shape[0]):
        pos_lbl = -(mean_diffs.shape[0] - p)
        mid = norms[p].median().item()
        print(f"  pos={pos_lbl:<4} — median norm={mid:.2f}")
    print(f"Suggested steering alpha (normalized direction): ~{norms.median():.0f}–{norms.median()*2:.0f}")
    print(f"  (paper uses coeff=1.0 on raw vector; equivalent alpha on unit-norm = norm magnitude)")

    n_layers = model_base.model.config.num_hidden_layers

    # Auto-select candidates if --top_n given
    candidate_filter = None
    if args.top_n is not None:
        explore_dir = os.path.join(cfg.artifact_path(), "explore_directions")
        candidate_filter = select_top_candidates(
            explore_dir=explore_dir,
            n_layers=n_layers,
            top_n=args.top_n,
            auroc_min=args.auroc_min,
            kl_max=args.kl_max,
            layer_min=args.layer_min,
        )

    # Step 2 – Full landscape exploration
    explore_dir = os.path.join(cfg.artifact_path(), "explore_directions")
    explore_directions(
        model_base=model_base,
        mean_diffs=mean_diffs,
        harmful_val=harmful_val,
        harmless_val=harmless_val,
        harmful_train=harmful_train,
        harmless_train=harmless_train,
        steering_alphas=tuple(args.steering_alphas),
        bypass_alphas=tuple(args.bypass_alphas),
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        artifact_dir=explore_dir,
        stages=args.stages,
        candidate_filter=candidate_filter,
    )


if __name__ == "__main__":
    main()
