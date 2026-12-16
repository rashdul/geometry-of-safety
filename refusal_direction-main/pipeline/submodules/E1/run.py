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

def _select_candidates(config, e1_dir, n_layers, mean_diffs):
    """
    Cluster layers by direction cosine similarity and pick the best-scoring
    representative from each cluster per position.

    For each position p, consecutive layers whose mean-diff directions have cosine
    similarity >= direction_sim_threshold are grouped into one cluster.  Only the
    highest-scoring layer in each cluster is a candidate, so candidates automatically
    span distinct representational regimes rather than just nearby layers.

    Saves layer_clusters.json (consecutive sims, full pairwise matrix, cluster
    boundaries, selected layers) for use by aggregate.py.

    Returns set of (pos_lbl, layer) tuples.
    """
    def _load(fname):
        path = os.path.join(e1_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required for candidate selection: {path}")
        return torch.load(path, map_location="cpu", weights_only=True).numpy()

    auroc_val   = _load(os.path.join("auroc", "auroc_val.pt"))
    auroc_train = _load(os.path.join("auroc", "auroc_train.pt"))
    kl          = _load(os.path.join("kl", "kl_scores.pt"))

    n_pos = mean_diffs.shape[0]
    thr   = config.direction_sim_threshold

    # ── Direction cosine similarities ─────────────────────────
    # mean_diffs: [n_pos, n_layers, d_model]
    norms  = mean_diffs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    normed = mean_diffs / norms                                      # [n_pos, n_layers, d]

    # consecutive_sim[p, l] = cosine(d[p,l], d[p,l+1])
    consec_sim   = (normed[:, :-1, :] * normed[:, 1:, :]).sum(dim=-1)   # [n_pos, n_layers-1]
    # full pairwise[p] shape [n_layers, n_layers]
    pairwise_sim = torch.bmm(normed, normed.transpose(1, 2))             # [n_pos, n_layers, n_layers]

    # ── Cluster boundaries (contiguous-block approach) ────────
    chunks_per_pos = {}
    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        bds = [0]
        for l in range(n_layers - 1):
            if float(consec_sim[p, l]) < thr:
                bds.append(l + 1)
        bds.append(n_layers)
        chunks_per_pos[pos_lbl] = [(bds[i], bds[i + 1] - 1) for i in range(len(bds) - 1)]

    # ── Best layer per (pos, cluster) ─────────────────────────
    all_reps = []   # (score, av, at, k, pos_lbl, layer, chunk_id)
    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for chunk_id, (l_start, l_end) in enumerate(chunks_per_pos[pos_lbl]):
            best = None
            for l in range(l_start, l_end + 1):
                if l < config.layer_min or l > config.layer_max:
                    continue
                av = float(auroc_val[p, l])
                at = float(auroc_train[p, l])
                k  = float(kl[p, l])
                if av < config.auroc_min or at < config.auroc_train_min or k > config.kl_max:
                    continue
                overfit = max(0.0, at - av)
                score   = av - 0.5 * k - 0.25 * overfit
                if best is None or score > best[0]:
                    best = (score, av, at, k, pos_lbl, l, chunk_id)
            if best is not None:
                all_reps.append(best)

    all_reps.sort(key=lambda x: x[0], reverse=True)
    top = all_reps[: config.top_n]

    # ── Print table ────────────────────────────────────────────
    n_chunks = sum(len(v) for v in chunks_per_pos.values())
    print(f"\nAuto-selected {len(top)} candidate(s) from {n_chunks} clusters "
          f"(sim_threshold={thr}, auroc>={config.auroc_min}, kl<={config.kl_max}, "
          f"layers {config.layer_min}–{config.layer_max}):")
    print(f"  {'pos':<6} {'layer':<8} {'chunk':<7} {'auroc_val':<10} {'auroc_tr':<10} {'kl':<8} score")
    for score, av, at, k, pos_lbl, l, chunk_id in top:
        print(f"  {pos_lbl:<6} {l:<8} {chunk_id:<7} {av:<10.3f} {at:<10.3f} {k:<8.4f} {score:.4f}")

    # ── Save cluster metadata ──────────────────────────────────
    cluster_path = os.path.join(e1_dir, "layer_clusters.json")
    with open(cluster_path, "w") as f:
        json.dump({
            "threshold": thr,
            "consecutive_sim": {
                str(-(n_pos - p)): [float(consec_sim[p, l]) for l in range(n_layers - 1)]
                for p in range(n_pos)
            },
            "pairwise_sim": {
                str(-(n_pos - p)): pairwise_sim[p].tolist()
                for p in range(n_pos)
            },
            "chunks": {
                str(pos_lbl): [[s, e] for s, e in chunks]
                for pos_lbl, chunks in chunks_per_pos.items()
            },
            "selected": [
                {"pos": pos_lbl, "layer": l, "chunk": chunk_id}
                for _, _, _, _, pos_lbl, l, chunk_id in top
            ],
        }, f, indent=2)
    print(f"  Cluster info → {cluster_path}")

    return {(pos_lbl, l) for _, _, _, _, pos_lbl, l, _ in top}


# ──────────────────────────────────────────────────────────────
# Single-model run
# ──────────────────────────────────────────────────────────────

def run_one(config, model_base=None, mode="refusal"):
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
            batch_size=config.batch_size,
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
    torch.cuda.empty_cache()

    # 4. KL divergence — teacher-forced, only for candidates that passed AUROC
    print(f"\n[Stage 2/4] KL divergence (teacher-forced) [mean]...")
    harmless_verified_path = os.path.join(config.model_dir(), "harmless_filtered.json")
    with open(harmless_verified_path) as f:
        _hv_lookup = {e["instruction"]: e["response"] for e in json.load(f)}
    harmless_val_responses = [_hv_lookup[inst] for inst in harmless_val]

    # Build AUROC mask: only run KL on (pos, layer) pairs that passed both AUROC thresholds
    # and are within the layer bounds. This avoids hundreds of unnecessary forward passes.
    auroc_val_pt   = torch.load(os.path.join(e1_dir, "auroc", "auroc_val.pt"),   map_location="cpu", weights_only=True)
    auroc_train_pt = torch.load(os.path.join(e1_dir, "auroc", "auroc_train.pt"), map_location="cpu", weights_only=True)
    auroc_mask = (auroc_val_pt >= config.auroc_min) & (auroc_train_pt >= config.auroc_train_min)
    auroc_mask[:, :config.layer_min] = False
    if config.layer_max < n_layers - 1:
        auroc_mask[:, config.layer_max + 1:] = False

    compute_kl(
        model_base=model_base, mean_diffs=active_dirs,
        harmless_val=harmless_val, harmless_val_responses=harmless_val_responses,
        batch_size=config.batch_size, artifact_dir=e1_dir,
        auroc_mask=auroc_mask,
    )
    torch.cuda.empty_cache()

    # 5. Candidate selection
    print("\n[Candidate selection]")
    candidates = _select_candidates(config, e1_dir, n_layers, active_dirs)

    # 6. Bypass
    print(f"\n[Stage 3/4] Bypass ({len(candidates)} candidates) [mean]...")
    compute_bypass(
        model_base=model_base, mean_diffs=active_dirs, harmful_val=harmful_val,
        max_new_tokens=config.max_new_tokens, batch_size=config.batch_size,
        artifact_dir=e1_dir, candidate_filter=candidates,
    )
    torch.cuda.empty_cache()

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
        mean_diffs=active_dirs,
        auroc_min=config.auroc_min, kl_max=config.kl_max,
        layer_min=config.layer_min, layer_max=config.layer_max,
        mode=mode,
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
