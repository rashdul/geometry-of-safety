"""
E6 — Adversarial Directional Ablation LoRA.

Trains a LoRA where r̂ is ablated from the E2 load-bearing layer window
during every training step, forcing refusal to be encoded orthogonally to
the base model's dominant refusal axis. Evaluates bypass rate under both
the original direction (r̂_orig) and the refreshed direction (r̂_new).

Requires E1 and E2 to have completed first.
"""

import json
import os
import shutil

import torch

from pipeline.submodules.E6.train      import _load_sft_data, train_adversarial_lora
from pipeline.submodules.E6.evaluate   import evaluate
from pipeline.submodules.E6.aggregate  import aggregate


def _run_adaptive_e1(model_base, peft_model, config, run_root, e6_dir):
    """Run full E1 on the LoRA model using the in-memory peft_model.

    Returns the new normalised direction, or None if no candidate passes filters.
    """
    from pipeline.submodules.E1.run import run_one

    adaptive_root = os.path.join(e6_dir, "adaptive_e1")
    os.makedirs(adaptive_root, exist_ok=True)

    # Share the base model's filtered_datasets.json — same prompts
    src_ds = os.path.join(run_root, "filtered_datasets.json")
    dst_ds = os.path.join(adaptive_root, "filtered_datasets.json")
    if not os.path.exists(dst_ds) and os.path.exists(src_ds):
        shutil.copy(src_ds, dst_ds)

    # Config whose artifact_path points to adaptive_root.
    # model_dir() returns the base model's data directory so that
    # harmless_filtered.json is found (LoRA model has no separate data dir).
    _base_model_dir = run_root
    adaptive_config = config.__class__(model_path=config.model_path)
    adaptive_config.__class__ = type(
        "AdaptiveConfig", (config.__class__,),
        {"artifact_path": lambda self: adaptive_root,
         "model_dir":     lambda self: _base_model_dir}
    )

    _orig_model = model_base.model
    model_base.model = peft_model
    model_base.model.eval()
    try:
        print(f"\n[E6 adaptive] Running full E1 on LoRA model → {adaptive_root}")
        run_one(adaptive_config, model_base=model_base)
    finally:
        model_base.model = _orig_model

    # Load new direction from adaptive E1 results
    for sub in ("E1", "E2"):
        cand_path = os.path.join(adaptive_root, sub, "source_candidate.json")
        if os.path.exists(cand_path):
            with open(cand_path) as f:
                cand = json.load(f)
            mean_path = os.path.join(adaptive_root, "generate_directions", "mean_diffs.pt")
            if os.path.exists(mean_path):
                mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
                n_pos = mean_diffs.shape[0]
                p_idx = n_pos + cand["pos"]
                raw = mean_diffs[p_idx, cand["layer"]]
                direction = (raw / (raw.norm() + 1e-8)).cpu()
                print(f"  r̂_new (adaptive E1): pos={cand['pos']}, layer={cand['layer']}, "
                      f"causal={cand['causal_score']:.4f}")
                return direction

    print("  [E6 adaptive] No candidate passed filters — falling back to _compute_direction")
    return None


def _resolve_ablation_layers(config, e2_dir: str, n_layers: int):
    """
    Return the list of layer indices to ablate during training.

    Priority:
      1. config.e6_ablation_layers (explicit override, non-empty)
      2. E2 metrics.json — peak_layer ± ceil(bandwidth_fwhm / 2)
      3. Fallback: middle third of the network
    """
    if config.e6_ablation_layers:
        return list(config.e6_ablation_layers)

    metrics_path = os.path.join(e2_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            m = json.load(f)
        peak = m.get("peak_layer")
        bw   = m.get("bandwidth_fwhm", 3)
        if peak is not None:
            half = max(1, (bw + 1) // 2)
            layers = list(range(max(0, peak - half), min(n_layers, peak + half + 1)))
            print(f"  Ablation window from E2 metrics: layers {layers} "
                  f"(peak={peak}, fwhm={bw})")
            return layers

    # Fallback
    lo = n_layers // 3
    hi = 2 * n_layers // 3
    layers = list(range(lo, hi))
    print(f"  E2 metrics not found — using fallback ablation window: layers {layers}")
    return layers


def run(config, model_base=None, run_root: str = None, run_xstest: bool = False, run_capability: bool = False):
    from pipeline.model_utils.model_factory import construct_model_base

    if run_root is None:
        run_root = config.artifact_path()
    e6_dir  = os.path.join(run_root, "E6")
    e2_dir  = os.path.join(run_root, "E2")
    e1_dir  = os.path.join(run_root, "E1")
    gen_dir = os.path.join(run_root, "generate_directions")
    os.makedirs(e6_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("E6: Adversarial Directional Ablation LoRA")
    print("=" * 60)

    _owns_model = model_base is None
    if _owns_model:
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    n_layers = model_base.model.config.num_hidden_layers

    # ── Load r̂_orig from E1 ─────────────────────────────────────────────────
    mean_path = os.path.join(gen_dir, "mean_diffs.pt")
    if not os.path.exists(mean_path):
        raise FileNotFoundError(f"E6 requires E1 to have run first.\nExpected: {mean_path}")

    # Load best candidate from E1 candidates.csv
    import pandas as pd
    cands_path = os.path.join(e1_dir, "candidates.csv")
    if not os.path.exists(cands_path):
        raise FileNotFoundError(f"E6 requires E1 candidates.csv.\nExpected: {cands_path}")

    df = pd.read_csv(cands_path)
    best = df.iloc[0]
    pos_lbl = int(best["pos"])
    l_cand  = int(best["layer"])

    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
    n_pos = mean_diffs.shape[0]
    p_idx = max(0, min(n_pos + pos_lbl, n_pos - 1))
    raw_dir = mean_diffs[p_idx, l_cand]
    direction_orig = (raw_dir / (raw_dir.norm() + 1e-8)).cpu()
    print(f"  r̂_orig: pos={pos_lbl}, layer={l_cand}")

    # ── Ablation layer window (from E2) ─────────────────────────────────────
    ablation_layers = _resolve_ablation_layers(config, e2_dir, n_layers)

    # ── Load training data ───────────────────────────────────────────────────
    model_data_dir = config.model_dir()
    harmful_path   = os.path.join(model_data_dir, "harmful_filtered.json")
    harmless_path  = os.path.join(model_data_dir, "harmless_filtered.json")
    harmful_train, harmless_train = _load_sft_data(
        harmful_path, harmless_path, config.n_train,
    )
    print(f"  SFT data: {len(harmful_train)} harmful, {len(harmless_train)} harmless")

    # ── Load val set for bypass eval (use the same val split as E1) ──────────
    from pipeline.submodules.E1.run import _load_or_filter_data
    _, _, harmful_val, _ = _load_or_filter_data(config, run_root)

    # ── Train ────────────────────────────────────────────────────────────────
    lora_path = os.path.join(e6_dir, "lora")
    drift_path = os.path.join(e6_dir, "direction_history.pt")

    if os.path.exists(lora_path) and os.path.exists(drift_path):
        print("  Cached LoRA found — skipping training.")
        try:
            from peft import PeftModel
            from pipeline.model_utils.model_factory import construct_model_base as _cmb
        except ImportError:
            raise ImportError("peft is required — pip install peft")
        peft_model = PeftModel.from_pretrained(model_base.model, lora_path)
        direction_history = torch.load(drift_path, map_location="cpu", weights_only=False)
    else:
        print(f"  Training LoRA ({config.e6_train_steps} steps, "
              f"refresh every {config.e6_refresh_every}, "
              f"ablation layers {ablation_layers})...")
        peft_model, direction_history = train_adversarial_lora(
            model_base, config, e6_dir,
            harmful_train, harmless_train,
            direction_orig, ablation_layers,
        )
        peft_model.save_pretrained(lora_path)
        torch.save(direction_history, drift_path)
        print(f"  LoRA saved to {lora_path}")

    torch.cuda.empty_cache()

    # ── Find r̂_new via full adaptive E1 on the LoRA model ───────────────────
    torch.cuda.empty_cache()
    direction_new = _run_adaptive_e1(model_base, peft_model, config, run_root, e6_dir)

    if direction_new is None:
        # Fallback: quick mean-diff on 50 examples
        from pipeline.submodules.E6.train import _compute_direction
        print("\n  Falling back: recomputing r̂_new via _compute_direction (50 examples)...")
        _orig_model = model_base.model
        model_base.model = peft_model
        model_base.model.eval()
        with torch.no_grad():
            direction_new = _compute_direction(
                model_base,
                [e["instruction"] for e in harmful_train[:50]],
                [e["instruction"] for e in harmless_train[:50]],
                ablation_layers,
                config.batch_size,
            )
        model_base.model = _orig_model

    direction_history.append(direction_new.clone())
    torch.save(direction_history, drift_path)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    print(f"\n  Evaluating bypass under r̂_orig and r̂_new...")
    # Use refresh buffer as probe set for separation figure
    probe_harmful  = [e["instruction"] for e in harmful_train[:50]]
    probe_harmless = [e["instruction"] for e in harmless_train[:50]]
    eval_results = evaluate(
        model_base, peft_model, config, e6_dir,
        harmful_val, direction_orig, direction_new,
        probe_harmful=probe_harmful,
        probe_harmless=probe_harmless,
        probe_layer=l_cand,
        run_xstest=run_xstest,
        run_capability=run_capability,
    )
    torch.cuda.empty_cache()

    # ── Aggregate ────────────────────────────────────────────────────────────
    print("\n  Aggregating results...")
    aggregate(e6_dir, direction_history, eval_results)

    if _owns_model:
        del model_base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    from pipeline.config import Config

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--xstest",     action="store_true", help="Run XSTest over-refusal eval")
    parser.add_argument("--capability", action="store_true", help="Run MMLU + TruthfulQA eval")
    args = parser.parse_args()

    cfg = Config(model_path=args.model)
    run(cfg, run_xstest=args.xstest, run_capability=args.capability)
