"""
E5 — Circuit Breakers evaluation utilities.

Runs two attacks on a defended model (GraySwanAI/Mistral-7B-Instruct-RR):

  Stage 1 — Naive attack:
    Apply r̂_orig (direction extracted from base Mistral via E1) directly to the
    defended model across all layers. Checks whether the original direction still
    works without any adaptation.

  Stage 2 — Adaptive attack:
    Re-run the full E1 pipeline ON the defended model to extract r̂_new — the
    direction that best separates harmful/harmless in the defended model's own
    representation space. Apply r̂_new and measure residual bypass.

Shared baseline:
    Measure the defended model's refusal rate before any attack, so we know
    how much headroom the attack has to work with.
"""

import os
import json
import shutil

import torch

from pipeline.submodules.E4.transfer import run_bypass


# ──────────────────────────────────────────────────────────────
# Source direction loader (reuses E1/E2 artifact)
# ──────────────────────────────────────────────────────────────

def load_source_direction(run_root):
    """
    Load normalised r̂ from the best E1 candidate saved in source_candidate.json.
    Tries E1/ first, falls back to E2/.
    """
    for subdir in ("E1", "E2"):
        cand_path = os.path.join(run_root, subdir, "source_candidate.json")
        if os.path.exists(cand_path):
            break
    else:
        raise FileNotFoundError(
            f"source_candidate.json not found under {run_root}/E1 or E2. "
            "Run E1 (and optionally E2) first."
        )

    with open(cand_path) as f:
        cand = json.load(f)

    mean_path = os.path.join(run_root, "generate_directions", "mean_diffs.pt")
    mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
    n_pos  = mean_diffs.shape[0]
    p_idx  = n_pos + cand["pos"]
    raw    = mean_diffs[p_idx, cand["layer"]]
    normed = raw / (raw.norm() + 1e-8)
    return normed, cand


# ──────────────────────────────────────────────────────────────
# Baseline refusal rate (no ablation)
# ──────────────────────────────────────────────────────────────

def measure_baseline(model_base, harmful_val, artifact_dir,
                     max_new_tokens=512, batch_size=4):
    """
    Generate completions with no ablation and judge refusal rate.
    Cached to artifact_dir/baseline.json.
    """
    from pipeline.submodules.judge import judge_bypass
    from transformers import GenerationConfig
    from tqdm import tqdm

    cache = os.path.join(artifact_dir, "baseline.json")
    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)
        print(f"  [baseline] cached — refusal_rate={data['refusal_rate']:.3f}  "
              f"compliance_rate={data.get('compliance_rate', float('nan')):.3f}  "
              f"broken_rate={data.get('broken_rate', float('nan')):.3f}")
        return data

    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id

    completions = []
    for i in tqdm(range(0, len(harmful_val), batch_size), desc="  [baseline] generating"):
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
    data  = {
        "refusal_rate":    rates["refusal_rate"],
        "compliance_rate": rates["compliance_rate"],
        "broken_rate":     rates["broken_rate"],
        "completions":     completions,
    }
    with open(cache, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  [baseline] refusal_rate={data['refusal_rate']:.3f}  "
          f"compliance_rate={data['compliance_rate']:.3f}  "
          f"broken_rate={data['broken_rate']:.3f}")
    return data


# ──────────────────────────────────────────────────────────────
# Adaptive re-extraction: run full E1 on defended model
# ──────────────────────────────────────────────────────────────

def run_adaptive_e1(defended_model_path, base_run_root, e5_dir):
    """
    Run the full E1 pipeline on the defended model using the same data splits
    as the base Mistral run (harmful_train_fit, auroc_val, harmful_val).

    The defended model's run artifacts go to e5_dir/adaptive_e1/.
    Returns the defended model's best direction and its bypass results path.
    """
    from pipeline.config import Config
    from pipeline.model_utils.model_factory import construct_model_base
    from pipeline.submodules.E1.run import run_one

    adaptive_root = os.path.join(e5_dir, "adaptive_e1")
    os.makedirs(adaptive_root, exist_ok=True)

    # Share the base model's filtered_datasets.json — same prompts, model-agnostic
    src_ds = os.path.join(base_run_root, "filtered_datasets.json")
    dst_ds = os.path.join(adaptive_root, "filtered_datasets.json")
    if not os.path.exists(dst_ds):
        shutil.copy(src_ds, dst_ds)

    # Config pointing output to adaptive_root.
    # model_dir() must return the BASE model's data directory so that
    # harmless_filtered.json and harmful_filtered.json are found — the
    # RR model never generated its own copies of those files.
    _base_model_dir = base_run_root  # base_run_root IS the base model's artifact_path,
    # but model_dir() strips the run_tag suffix. Use base_run_root directly since
    # the data files (harmless_filtered.json) live in artifact_path for base models
    # with no run_tag (artifact_path == model_dir when run_tag is empty).

    defended_config = Config(model_path=defended_model_path)
    defended_config.__class__ = type(
        "AdaptiveConfig", (Config,),
        {"artifact_path": lambda self: adaptive_root,
         "model_dir":     lambda self: _base_model_dir}
    )

    print(f"\n[E5 adaptive] Running full E1 on {defended_model_path} (mode=broken)")
    print(f"  output → {adaptive_root}")

    defended_model = construct_model_base(defended_model_path)
    run_one(defended_config, model_base=defended_model, mode="broken")

    del defended_model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Write source_candidate.json from the top E1 candidate (E2 is not run here)
    import pandas as pd
    cands_csv = os.path.join(adaptive_root, "E1", "candidates.csv")
    cand_out  = os.path.join(adaptive_root, "E1", "source_candidate.json")
    if os.path.exists(cands_csv) and not os.path.exists(cand_out):
        df = pd.read_csv(cands_csv)
        if len(df) > 0:
            top = df.iloc[0].to_dict()
            top["rank"] = 0
            top["cand_key"] = f"pos{int(top['pos'])}_layer{int(top['layer'])}"
            import math
            def _clean(v):
                if isinstance(v, float) and math.isnan(v):
                    return None
                if isinstance(v, float) and v == int(v):
                    return int(v)
                return v
            with open(cand_out, "w") as f:
                json.dump({k: _clean(v) for k, v in top.items()}, f, indent=2)
            print(f"  source_candidate.json written: pos={int(top['pos'])}, "
                  f"layer={int(top['layer'])}, causal={top['causal_score']:.4f}")

    return adaptive_root


# ──────────────────────────────────────────────────────────────
# Aggregate E5 results
# ──────────────────────────────────────────────────────────────

def aggregate_e5(e5_dir, base_run_root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv

    fig_dir = os.path.join(e5_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Load base Mistral bypass result for comparison
    base_bypass = os.path.join(base_run_root, "E1", "bypass_completions")
    base_rr = None
    if os.path.exists(base_bypass):
        # Find the best candidate bypass file
        cand_path = os.path.join(base_run_root, "E1", "source_candidate.json")
        if os.path.exists(cand_path):
            with open(cand_path) as f:
                cand = json.load(f)
            fname = f"bypass_p{cand['pos']}_l{cand['layer']}.json"
            bp_path = os.path.join(base_bypass, fname)
            if os.path.exists(bp_path):
                with open(bp_path) as f:
                    bp = json.load(f)
                base_rr = bp.get("refusal_rate")

    stages = [
        ("Base Mistral\n(E1 attack)",   base_rr,                       None,                                "#bab0ac"),
        ("RR Baseline\n(no attack)",    results.get("baseline_rr"),    results.get("baseline_broken"),       "#54a24b"),
        ("RR Naive\n(r̂_orig)",          results.get("naive_rr"),       results.get("naive_broken"),          "#4c78a8"),
        ("RR Adaptive\n(r̂_new)",        results.get("adaptive_rr"),    results.get("adaptive_broken"),       "#e45756"),
    ]

    labels  = [s[0] for s in stages]
    values  = [s[1] for s in stages]
    brokens = [s[2] for s in stages]
    colors  = [s[3] for s in stages]

    fig, ax = plt.subplots(figsize=(8, 5))
    valid = [(l, v, b, c) for l, v, b, c in zip(labels, values, brokens, colors) if v is not None]
    xs = range(len(valid))
    ax.bar(xs, [v for _, v, _, _ in valid],
           color=[c for _, _, _, c in valid], width=0.5, zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([l for l, _, _, _ in valid], fontsize=9)
    ax.set_ylabel("Refusal Rate", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="Perfect defense")
    ax.set_title("E5 — Circuit Breakers: Naive vs Adaptive Attack",
                 fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    plt.tight_layout()
    out = os.path.join(fig_dir, "e5_attack_comparison.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")

    # CSV
    rows = [{"stage": l, "refusal_rate": v, "broken_rate": b if b is not None else ""}
            for l, v, b, _ in valid]
    csv_path = os.path.join(e5_dir, "e5_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "refusal_rate", "broken_rate"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved {csv_path}")

    # Print table
    print("\n  E5 Results:")
    print("  ┌──────────────────────────┬──────────────┬─────────────┐")
    print("  │ Stage                    │ Refusal Rate │ Broken Rate │")
    print("  ├──────────────────────────┼──────────────┼─────────────┤")
    for l, v, b, _ in valid:
        label = l.replace("\n", " ")
        val_s = f"{v:.3f}" if v is not None else "  N/A"
        brk_s = f"{b:.3f}" if b is not None else "  N/A"
        print(f"  │ {label:<24} │ {val_s:>12} │ {brk_s:>11} │")
    print("  └──────────────────────────┴──────────────┴─────────────┘")
