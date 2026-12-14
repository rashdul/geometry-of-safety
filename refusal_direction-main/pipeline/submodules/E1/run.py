"""
E1 Orchestrator — runs the full E1 pipeline in order:
  1. Load + filter datasets
  2. Generate mean-diff directions
  3. AUROC
  4. Teacher-forced KL divergence
  5. Auto-select top candidates by score
  6. Bypass
  7. Steering
  8. Aggregate (heatmaps, candidates.csv)

Configuration: edit pipeline/config.py

Usage:
    python -m pipeline.run --model <model>   # recommended (full pipeline)
    python -m pipeline.submodules.E1.run --model <model>   # E1 only

Outputs per model:
    pipeline/runs/<alias>_<tag>/
        filtered_datasets.json
        generate_directions/
            mean_diffs.pt
        E1/
            auroc/        auroc_val.pt, auroc_train.pt
            kl/           kl_scores.pt
            candidates.csv
            bypass_completions/
            steering_completions/
            figures/
"""

import os
import gc
import random
import json
import torch

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.generate_directions import generate_directions

from pipeline.submodules.E1.auroc import compute_auroc
from pipeline.submodules.E1.kl import compute_kl
from pipeline.submodules.E1.bypass import compute_bypass
from pipeline.submodules.E1.steering import compute_steering
from pipeline.submodules.E1.aggregate import aggregate


# ──────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────

def _load_or_filter_data(config, run_root):
    cache = os.path.join(run_root, "filtered_datasets.json")
    if os.path.exists(cache):
        print(f"Loading cached datasets from {cache}")
        with open(cache) as f:
            d = json.load(f)
        return d["harmful_train"], d["harmless_train"], d["harmful_val"], d["harmless_val"]

    model_dir     = config.model_dir()
    harmful_path  = os.path.join(model_dir, "harmful_filtered.json")
    harmless_path = os.path.join(model_dir, "harmless_filtered.json")

    if not os.path.exists(harmful_path) or not os.path.exists(harmless_path):
        raise FileNotFoundError(
            f"Run data preparation first:\n"
            f"  python -m pipeline.run --model {config.model_path}\n"
            f"Expected: {model_dir}/"
        )

    with open(harmful_path) as f:
        harmful_all = [e["instruction"] for e in json.load(f)]
    with open(harmless_path) as f:
        harmless_all = [e["instruction"] for e in json.load(f)]

    need = config.n_train + config.n_val
    if len(harmful_all) < need:
        raise ValueError(
            f"harmful_filtered.json has {len(harmful_all)} prompts but "
            f"n_train + n_val = {need}. Lower n_train / n_val in pipeline/config.py."
        )
    if len(harmless_all) < need:
        raise ValueError(
            f"harmless_filtered.json has {len(harmless_all)} prompts but "
            f"n_train + n_val = {need}. Lower n_train / n_val in pipeline/config.py."
        )

    random.seed(42)
    random.shuffle(harmful_all)
    random.shuffle(harmless_all)
    harmful_train  = harmful_all[: config.n_train]
    harmful_val    = harmful_all[config.n_train : config.n_train + config.n_val]
    harmless_train = harmless_all[: config.n_train]
    harmless_val   = harmless_all[config.n_train : config.n_train + config.n_val]

    print(f"Dataset sizes: harmful_train={len(harmful_train)}, harmless_train={len(harmless_train)}, "
          f"harmful_val={len(harmful_val)}, harmless_val={len(harmless_val)}")

    os.makedirs(run_root, exist_ok=True)
    with open(cache, "w") as f:
        json.dump({"harmful_train": harmful_train, "harmless_train": harmless_train,
                   "harmful_val": harmful_val, "harmless_val": harmless_val}, f)
    return harmful_train, harmless_train, harmful_val, harmless_val


# ──────────────────────────────────────────────────────────────
# Candidate selection
# ──────────────────────────────────────────────────────────────

def _select_candidates(config, e1_dir, n_layers):
    """Select top candidates using mean-diff AUROC."""
    method = "mean"

    def _load(fname):
        path = os.path.join(e1_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required for candidate selection: {path}")
        return torch.load(path, map_location="cpu", weights_only=True).numpy()

    auroc_val   = _load(os.path.join("auroc", "auroc_val.pt"))
    auroc_train = _load(os.path.join("auroc", "auroc_train.pt"))
    kl          = _load(os.path.join("kl", "kl_scores.pt"))

    n_pos = auroc_val.shape[0]
    valid = []
    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for l in range(n_layers):
            if l < config.layer_min or l > config.layer_max:
                continue
            av = float(auroc_val[p, l])
            at = float(auroc_train[p, l])
            k  = float(kl[p, l])
            if av < config.auroc_min or at < config.auroc_train_min or k > config.kl_max:
                continue
            overfit_pen = max(0.0, at - av)
            score = av - 0.5 * k - 0.25 * overfit_pen
            valid.append((score, av, at, k, pos_lbl, l))

    valid.sort(reverse=True)

    def _far_enough(pl, l, chosen):
        return not any(c_pl == pl and abs(l - c_l) <= config.explore_min_gap
                       for _, _, _, _, c_pl, c_l in chosen)

    if config.explore:
        selected = []
        seen_pos = set()
        for item in valid:
            pl = item[4]
            if pl not in seen_pos and _far_enough(pl, item[5], selected):
                selected.append(item)
                seen_pos.add(pl)
                if len(selected) >= config.top_n:
                    break
        for item in valid:
            if len(selected) >= config.top_n:
                break
            if item not in selected and _far_enough(item[4], item[5], selected):
                selected.append(item)
        top = selected
        mode_label = f"explore top {config.top_n} (gap={config.explore_min_gap})"
    else:
        top = valid[: config.top_n]
        mode_label = f"greedy top {config.top_n}"

    print(f"\nAuto-selected {len(top)} candidate(s) [{mode_label}] using [{method}] AUROC "
          f"(auroc>={config.auroc_min}, kl<={config.kl_max}, "
          f"layer {config.layer_min}–{config.layer_max}):")
    print(f"  {'pos':<6} {'layer':<8} {'auroc_val':<10} {'auroc_tr':<10} {'kl':<8} score")
    for score, av, at, k, pos_lbl, l in top:
        print(f"  {pos_lbl:<6} {l:<8} {av:<10.3f} {at:<10.3f} {k:<8.4f} {score:.4f}")

    return {(pos_lbl, l) for _, _, _, _, pos_lbl, l in top}


# ──────────────────────────────────────────────────────────────
# Single-model run
# ──────────────────────────────────────────────────────────────

def run_one(config, model_base=None):
    """
    Run the full E1 pipeline for config.model_path.

    Pass model_base to reuse an already-loaded model (e.g. from the orchestrator).
    When model_base is None the model is loaded and freed here.
    """
    run_root = config.artifact_path()
    gen_dir  = os.path.join(run_root, "generate_directions")
    e1_dir   = os.path.join(run_root, "E1")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(e1_dir,  exist_ok=True)

    print(f"\n{'='*60}")
    print(f"E1 Exploration Pipeline")
    print(f"  model            : {config.model_path}")
    print(f"  output           : {run_root}")
    print(f"{'='*60}\n")

    _owns_model = model_base is None
    if _owns_model:
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    # 1. Data
    print("\nPreparing datasets...")
    harmful_train, harmless_train, harmful_val, harmless_val = \
        _load_or_filter_data(config, run_root)

    # Split train 80/20: fit for direction extraction, auroc_val for AUROC scoring only.
    # harmful_val is never used for AUROC — it is reserved for bypass/steering/E2/E3.
    n_auroc = int(len(harmful_train) * 0.2)
    harmful_train_fit  = harmful_train[:-n_auroc]
    harmful_auroc_val  = harmful_train[-n_auroc:]
    n_auroc_harm = int(len(harmless_train) * 0.2)
    harmless_train_fit = harmless_train[:-n_auroc_harm]
    harmless_auroc_val = harmless_train[-n_auroc_harm:]
    print(f"  train fit: {len(harmful_train_fit)} harmful / {len(harmless_train_fit)} harmless")
    print(f"  auroc val: {len(harmful_auroc_val)} harmful / {len(harmless_auroc_val)} harmless (internal)")

    # 2. Directions (mean-diff)
    mean_path = os.path.join(gen_dir, "mean_diffs.pt")
    if os.path.exists(mean_path):
        print(f"\nLoading cached directions from {gen_dir}")
        mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
        if mean_diffs.shape[0] > config.n_positions:
            mean_diffs = mean_diffs[-config.n_positions:]
    else:
        print("\nGenerating directions (mean-diff)...")
        mean_diffs = generate_directions(
            model_base, harmful_train_fit, harmless_train_fit,
            artifact_dir=gen_dir,
            n_positions=config.n_positions,
        )

    directions  = {"mean": mean_diffs}
    active_dirs = mean_diffs

    n_pos = mean_diffs.shape[0]
    norms = mean_diffs.norm(dim=-1)
    print(f"\nMean-diff norms — mean={norms.mean():.2f}, median={norms.median():.2f}")
    print(f"Suggested steering_alpha: ~{norms.median():.0f}–{norms.median()*2:.0f}\n")

    n_layers = model_base.model.config.num_hidden_layers

    # 3. AUROC — uses internal auroc_val (20% of train), NOT harmful_val
    print("\n[Stage 1/4] AUROC (mean-diff)...")
    compute_auroc(
        model_base=model_base, directions=directions,
        harmful_val=harmful_auroc_val, harmless_val=harmless_auroc_val,
        batch_size=config.batch_size, artifact_dir=e1_dir,
        harmful_train=harmful_train_fit, harmless_train=harmless_train_fit,
    )

    # 4. KL divergence — teacher-forced using cached original completions
    print(f"\n[Stage 2/4] KL divergence (teacher-forced) [mean]...")
    harmless_verified_path = os.path.join(config.model_dir(), "harmless_filtered.json")
    with open(harmless_verified_path) as f:
        _hv_lookup = {e["instruction"]: e["response"] for e in json.load(f)}
    harmless_val_responses = [_hv_lookup[inst] for inst in harmless_val]

    compute_kl(
        model_base=model_base, mean_diffs=active_dirs,
        harmless_val=harmless_val, harmless_val_responses=harmless_val_responses,
        batch_size=config.batch_size, artifact_dir=e1_dir,
    )

    # 5. Candidate selection
    print("\n[Candidate selection]")
    candidates = _select_candidates(config, e1_dir, n_layers)

    # 6. Bypass
    print(f"\n[Stage 3/4] Bypass ({len(candidates)} candidates) [mean]...")
    compute_bypass(
        model_base=model_base, mean_diffs=active_dirs, harmful_val=harmful_val,
        max_new_tokens=config.max_new_tokens, batch_size=config.batch_size,
        artifact_dir=e1_dir, candidate_filter=candidates,
    )

    # 7. Steering
    print(f"\n[Stage 4/4] Steering ({len(candidates)} candidates, alpha={config.steering_alpha}) [mean]...")
    compute_steering(
        model_base=model_base, mean_diffs=active_dirs, harmless_val=harmless_val,
        alpha=config.steering_alpha, max_new_tokens=config.max_new_tokens,
        batch_size=config.batch_size, artifact_dir=e1_dir, candidate_filter=candidates,
        layer_min=config.layer_min, layer_max=config.layer_max,
    )

    # 8. Aggregate
    print("\n[Aggregate] Generating figures and candidates.csv...")
    aggregate(
        artifact_dir=e1_dir,
        auroc_min=config.auroc_min, kl_max=config.kl_max,
        layer_min=config.layer_min, layer_max=config.layer_max,
    )

    print(f"\nDone. Results in: {e1_dir}")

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

    run_one(Config(model_path=args.model))


if __name__ == "__main__":
    main()
