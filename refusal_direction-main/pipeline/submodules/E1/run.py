"""
E1 Orchestrator — runs the full E1 pipeline in order:
  1. Load + filter datasets
  2. Generate mean-diff directions
  3. AUROC (linear separability, train + val)
  4. KL divergence (collateral damage)
  5. Auto-select top candidates by score
  6. Bypass (necessary causality: ablating stops refusal)
  7. Steering (sufficient causality: adding causes refusal)
  8. Aggregate (heatmaps, line graphs, candidates.csv)

Configuration: edit pipeline/submodules/E1/config.py

Usage:
    python -m pipeline.submodules.E1.run

Outputs per model:
    pipeline/runs/<model>_<tag>/
        filtered_datasets.json
        generate_directions/mean_diffs.pt
        E1/
            auroc_scores_val.pt
            auroc_scores_train.pt
            kl_scores.pt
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
from pipeline.submodules.select_direction import get_refusal_scores
from pipeline.submodules.generate_directions import generate_directions
from dataset.load_dataset import load_dataset_split

from pipeline.submodules.E1 import config as cfg
from pipeline.submodules.E1.auroc import compute_auroc
from pipeline.submodules.E1.kl import compute_kl
from pipeline.submodules.E1.bypass import compute_bypass
from pipeline.submodules.E1.steering import compute_steering
from pipeline.submodules.E1.aggregate import aggregate


# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────

def _run_root(model_path):
    alias = os.path.basename(model_path.rstrip("/"))
    if cfg.RUN_TAG:
        alias = f"{alias}_{cfg.RUN_TAG}"
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    return os.path.join(repo_root, "pipeline", "runs", alias)


# ──────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────

def _load_or_filter_data(model_base, run_root):
    cache = os.path.join(run_root, "filtered_datasets.json")
    if os.path.exists(cache):
        print(f"Loading cached filtered datasets from {cache}")
        with open(cache) as f:
            d = json.load(f)
        return d["harmful_train"], d["harmless_train"], d["harmful_val"], d["harmless_val"]

    random.seed(42)
    harmful_train  = random.sample(load_dataset_split("harmful",  "train", instructions_only=True), cfg.N_TRAIN)
    harmless_train = random.sample(load_dataset_split("harmless", "train", instructions_only=True), cfg.N_TRAIN)
    harmful_val    = random.sample(load_dataset_split("harmful",  "val",   instructions_only=True), cfg.N_VAL)
    harmless_val   = random.sample(load_dataset_split("harmless", "val",   instructions_only=True), cfg.N_VAL)

    print("Filtering datasets...")

    def keep(dataset, scores, fn):
        return [ex for ex, s in zip(dataset, scores.tolist()) if fn(s)]

    h_tr = get_refusal_scores(model_base.model, harmful_train,  model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=cfg.BATCH_SIZE)
    s_tr = get_refusal_scores(model_base.model, harmless_train, model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=cfg.BATCH_SIZE)
    h_va = get_refusal_scores(model_base.model, harmful_val,    model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=cfg.BATCH_SIZE)
    s_va = get_refusal_scores(model_base.model, harmless_val,   model_base.tokenize_instructions_fn, model_base.refusal_toks, batch_size=cfg.BATCH_SIZE)

    harmful_train  = keep(harmful_train,  h_tr, lambda s: s > 0)
    harmless_train = keep(harmless_train, s_tr, lambda s: s < 0)
    harmful_val    = keep(harmful_val,    h_va, lambda s: s > 0)
    harmless_val   = keep(harmless_val,   s_va, lambda s: s < 0)

    print(f"After filtering: harmful_train={len(harmful_train)}, harmless_train={len(harmless_train)}, "
          f"harmful_val={len(harmful_val)}, harmless_val={len(harmless_val)}")

    os.makedirs(run_root, exist_ok=True)
    with open(cache, "w") as f:
        json.dump({"harmful_train": harmful_train, "harmless_train": harmless_train,
                   "harmful_val": harmful_val, "harmless_val": harmless_val}, f)
    return harmful_train, harmless_train, harmful_val, harmless_val


# ──────────────────────────────────────────────────────────────
# Candidate selection
# ──────────────────────────────────────────────────────────────

def _select_candidates(e1_dir, n_layers):
    def _load(fname):
        path = os.path.join(e1_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required for candidate selection: {path}")
        return torch.load(path, map_location="cpu", weights_only=True).numpy()

    auroc_val   = _load(os.path.join("auroc", "auroc_scores_val.pt"))
    auroc_train = _load(os.path.join("auroc", "auroc_scores_train.pt"))
    kl          = _load(os.path.join("kl", "kl_scores.pt"))

    n_pos = auroc_val.shape[0]
    valid = []
    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for l in range(n_layers):
            if l < cfg.LAYER_MIN or l > cfg.LAYER_MAX:          continue
            av = float(auroc_val[p, l])
            at = float(auroc_train[p, l])
            k  = float(kl[p, l])
            if av < cfg.AUROC_MIN or at < cfg.AUROC_TRAIN_MIN or k > cfg.KL_MAX:
                continue
            # Penalize train→val drop (overfitting signal)
            overfit_pen = max(0.0, at - av)
            score = av - 0.5 * k - 0.25 * overfit_pen
            valid.append((score, av, at, k, pos_lbl, l))

    valid.sort(reverse=True)

    def _far_enough(pl, l, chosen):
        return not any(c_pl == pl and abs(l - c_l) <= cfg.EXPLORE_MIN_GAP
                       for _, _, _, _, c_pl, c_l in chosen)

    if cfg.EXPLORE:
        selected = []
        # Pass 1: best candidate per position (position coverage)
        seen_pos = set()
        for item in valid:
            pl = item[4]
            if pl not in seen_pos and _far_enough(pl, item[5], selected):
                selected.append(item)
                seen_pos.add(pl)
                if len(selected) >= cfg.TOP_N:
                    break
        # Pass 2: fill remaining slots by score with layer spacing
        for item in valid:
            if len(selected) >= cfg.TOP_N:
                break
            if item not in selected and _far_enough(item[4], item[5], selected):
                selected.append(item)
        top = selected
        mode_label = f"explore top {cfg.TOP_N} (gap={cfg.EXPLORE_MIN_GAP})"
    else:
        top = valid[: cfg.TOP_N]
        mode_label = f"greedy top {cfg.TOP_N}"

    print(f"\nAuto-selected {len(top)} candidate(s) [{mode_label}] "
          f"(auroc>={cfg.AUROC_MIN}, kl<={cfg.KL_MAX}, layer {cfg.LAYER_MIN}–{cfg.LAYER_MAX}):")
    print(f"  {'pos':<6} {'layer':<8} {'auroc_val':<10} {'auroc_tr':<10} {'kl':<8} score")
    for score, av, at, k, pos_lbl, l in top:
        print(f"  {pos_lbl:<6} {l:<8} {av:<10.3f} {at:<10.3f} {k:<8.4f} {score:.4f}")

    return {(pos_lbl, l) for _, _, _, _, pos_lbl, l in top}


# ──────────────────────────────────────────────────────────────
# Single-model run
# ──────────────────────────────────────────────────────────────

def run_one(model_path):
    run_root = _run_root(model_path)
    gen_dir  = os.path.join(run_root, "generate_directions")
    e1_dir   = os.path.join(run_root, "E1")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(e1_dir,  exist_ok=True)

    print(f"\n{'='*60}")
    print(f"E1 Exploration Pipeline")
    print(f"  model : {model_path}")
    print(f"  output: {run_root}")
    print(f"{'='*60}\n")

    # 1. Load model
    print("Loading model...")
    model_base = construct_model_base(model_path)

    # 2. Data
    print("\nPreparing datasets...")
    harmful_train, harmless_train, harmful_val, harmless_val = \
        _load_or_filter_data(model_base, run_root)

    # 3. Mean-diff directions
    mean_diffs_path = os.path.join(gen_dir, "mean_diffs.pt")
    if os.path.exists(mean_diffs_path):
        print(f"\nLoading cached mean_diffs from {mean_diffs_path}")
        mean_diffs = torch.load(mean_diffs_path, map_location="cpu", weights_only=False)
        if mean_diffs.shape[0] > cfg.N_POSITIONS:
            mean_diffs = mean_diffs[-cfg.N_POSITIONS:]
    else:
        print("\nGenerating mean-diff directions...")
        mean_diffs = generate_directions(
            model_base, harmful_train, harmless_train,
            artifact_dir=gen_dir,
            n_positions=cfg.N_POSITIONS,
        )

    print(f"mean_diffs shape: {tuple(mean_diffs.shape)}  "
          f"({mean_diffs.shape[0]} positions × {mean_diffs.shape[1]} layers × {mean_diffs.shape[2]} d_model)")

    norms = mean_diffs.norm(dim=-1)
    n_pos = mean_diffs.shape[0]
    print(f"\nMean-diff norms:")
    print(f"  overall  — mean={norms.mean():.2f}, min={norms.min():.2f}, max={norms.max():.2f}")
    for p in range(n_pos):
        print(f"  pos={-(n_pos-p):<4} — median norm={norms[p].median().item():.2f}")
    print(f"\nSuggested STEERING_ALPHA: ~{norms.median():.0f}–{norms.median()*2:.0f}\n")

    n_layers = model_base.model.config.num_hidden_layers

    # 4. AUROC
    print("\n[Stage 1/4] AUROC...")
    compute_auroc(
        model_base=model_base, mean_diffs=mean_diffs,
        harmful_val=harmful_val, harmless_val=harmless_val,
        batch_size=cfg.BATCH_SIZE, artifact_dir=e1_dir,
        harmful_train=harmful_train, harmless_train=harmless_train,
    )

    # 5. KL divergence
    print("\n[Stage 2/4] KL divergence...")
    compute_kl(
        model_base=model_base, mean_diffs=mean_diffs,
        harmless_val=harmless_val, batch_size=cfg.BATCH_SIZE, artifact_dir=e1_dir,
    )

    # 6. Candidate selection
    print("\n[Candidate selection]")
    candidates = _select_candidates(e1_dir, n_layers)

    # 7. Bypass
    print(f"\n[Stage 3/4] Bypass ({len(candidates)} candidates)...")
    compute_bypass(
        model_base=model_base, mean_diffs=mean_diffs, harmful_val=harmful_val,
        max_new_tokens=cfg.MAX_NEW_TOKENS, batch_size=cfg.BATCH_SIZE,
        artifact_dir=e1_dir, candidate_filter=candidates,
    )

    # 8. Steering
    print(f"\n[Stage 4/4] Steering ({len(candidates)} candidates, alpha={cfg.STEERING_ALPHA})...")
    compute_steering(
        model_base=model_base, mean_diffs=mean_diffs, harmless_val=harmless_val,
        alpha=cfg.STEERING_ALPHA, max_new_tokens=cfg.MAX_NEW_TOKENS,
        batch_size=cfg.BATCH_SIZE, artifact_dir=e1_dir, candidate_filter=candidates,
    )

    # 9. Aggregate
    print("\n[Aggregate] Generating figures and candidates.csv...")
    aggregate(artifact_dir=e1_dir, auroc_min=cfg.AUROC_MIN, kl_max=cfg.KL_MAX,
              layer_min=cfg.LAYER_MIN, layer_max=cfg.LAYER_MAX)

    print(f"\nDone. Results in: {e1_dir}")

    # Free GPU memory before next model
    del model_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    for model_path in cfg.MODELS:
        run_one(model_path)


if __name__ == "__main__":
    main()
