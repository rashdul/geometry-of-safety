"""
E2 — Aggregate: load single-layer ablation results and plot refusal rate vs layer.
"""

import os
import glob
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def aggregate(artifact_dir, layer_min, layer_max, e1_candidate_layers=None):
    """
    Load per-layer ablation JSONs and produce:
      figures/e2_refusal_vs_layer.png  — refusal rate line plot with candidate markers

    e1_candidate_layers: optional set/list of layer ints from E1 (marked on plot).
    """
    comp_dir = os.path.join(artifact_dir, "ablation_completions")
    fig_dir  = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Load all layer results
    records = {}
    for fname in glob.glob(os.path.join(comp_dir, "layer*.json")):
        with open(fname) as f:
            d = json.load(f)
        records[d["layer"]] = d

    if not records:
        print("  E2 aggregate: no results found, skipping.")
        return

    layers        = sorted(records.keys())
    refusal_rates = [records[l]["refusal_rate"] for l in layers]

    # ── Plot ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(layers, refusal_rates, marker="o", linewidth=1.8, markersize=4,
            color="#1f77b4", label="Refusal rate after ablation")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Refusal rate", fontsize=12)
    ax.set_ylim(-0.05, 1.05)

    # Mark E1 candidate layers
    if e1_candidate_layers:
        for cl in e1_candidate_layers:
            if cl in records:
                ax.axvline(cl, color="red", linewidth=0.8, linestyle=":", alpha=0.7)
        ax.axvline(None, color="red", linewidth=0.8, linestyle=":", alpha=0.7,
                   label="E1 candidate layer")

    # Mark layer with lowest refusal rate (most load-bearing)
    min_layer = layers[int(np.argmin(refusal_rates))]
    min_rate  = min(refusal_rates)
    ax.axvline(min_layer, color="green", linewidth=1.2, linestyle="--", alpha=0.8,
               label=f"Most load-bearing (layer {min_layer}, rate={min_rate:.2f})")

    ax.set_title("E2: Layer Sensitivity Analysis — Refusal Rate Under Single-Layer Ablation",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(layers[::2])
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out = os.path.join(fig_dir, "e2_refusal_vs_layer.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")

    # Print summary table
    print(f"\n  E2 Layer Sensitivity Summary (layer range {layer_min}–{layer_max}):")
    print(f"  {'layer':<8} {'refusal_rate'}")
    for l in layers:
        flag = " ← most load-bearing" if l == min_layer else ""
        e1   = " [E1]" if e1_candidate_layers and l in e1_candidate_layers else ""
        print(f"  {l:<8} {records[l]['refusal_rate']:.3f}{e1}{flag}")
