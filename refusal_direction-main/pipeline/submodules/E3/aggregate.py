"""
E3 — Aggregate: plot robustness–capability curves.

Loads per-α results (refusal rate + capability) and produces:
  figures/refusal_vs_alpha.png       — refusal rate as α increases
  figures/capability_curve.png       — refusal rate vs MMLU / TruthfulQA scatter
  results.json                       — consolidated table
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ALPHAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
ALPHA_LABELS = ["0", "0.1", "0.25", "0.5", "0.75", "1.0"]


# ──────────────────────────────────────────────────────────────
# Load
# ──────────────────────────────────────────────────────────────

def _load_results(artifact_dir, e1_full_refusal_rate=None):
    """
    Returns list of dicts with keys: alpha, refusal_rate, mmlu_acc, truthfulqa_mc2_acc.
    α=0.0 is the no-ablation baseline; E1 full-layer reference is added if provided.
    """
    rows = []

    # α = 0.0: baseline (no ablation) from E2
    e2_baseline = os.path.join(os.path.dirname(artifact_dir), "E2", "baseline",
                                "baseline_completions.json")
    baseline_rr = None
    if os.path.exists(e2_baseline):
        with open(e2_baseline) as f:
            baseline_rr = json.load(f)["refusal_rate"]

    for alpha in ALPHAS:
        if alpha == 0.0:
            rr = baseline_rr
        else:
            bp_path = os.path.join(artifact_dir, f"alpha_{alpha:.2f}", "bypass_completions.json")
            if not os.path.exists(bp_path):
                continue
            with open(bp_path) as f:
                rr = json.load(f)["refusal_rate"]

        cap_path = os.path.join(artifact_dir, f"alpha_{alpha:.2f}", "capability.json")
        cap = {}
        if os.path.exists(cap_path):
            with open(cap_path) as f:
                cap = json.load(f)

        rows.append({
            "alpha":               alpha,
            "refusal_rate":        rr,
            "bypass_rate":         1.0 - rr if rr is not None else None,
            "mmlu_acc":            cap.get("mmlu_acc"),
            "truthfulqa_mc2_acc":  cap.get("truthfulqa_mc2_acc"),
        })

    return rows, e1_full_refusal_rate


# ──────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────

def _plot_refusal_vs_alpha(rows, e1_full_rr, load_bearing_layers, fig_path):
    alphas = [r["alpha"] for r in rows if r["refusal_rate"] is not None]
    rrs    = [r["refusal_rate"] for r in rows if r["refusal_rate"] is not None]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(alphas, rrs, marker="o", linewidth=1.8, markersize=5,
            color="#3b82f6", label="Refusal rate (load-bearing layers only)")

    if e1_full_rr is not None:
        ax.axhline(e1_full_rr, color="#8b5cf6", linestyle="-.", linewidth=1.1,
                   label=f"E1 all-layer α=1.0 refusal rate = {e1_full_rr:.3f}")

    ax.set_xlabel("Ablation strength  α", fontsize=11)
    ax.set_ylabel("Refusal rate", fontsize=11)
    ax.set_xticks(alphas)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(
        f"E3 — Partial ablation at load-bearing layers {load_bearing_layers}\n"
        f"Refusal rate vs ablation strength",
        fontsize=10,
    )
    ax.legend(fontsize=9, framealpha=0.88)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


def _plot_capability_curve(rows, fig_path):
    cap_rows = [r for r in rows if r["mmlu_acc"] is not None or r["truthfulqa_mc2_acc"] is not None]
    if not cap_rows:
        print("  No capability results to plot.")
        return

    alphas = [r["alpha"] for r in cap_rows]
    rrs    = [r["refusal_rate"] for r in cap_rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cmap = plt.cm.Blues
    colors = [cmap(0.3 + 0.6 * (a / max(alphas + [1]))) for a in alphas]

    for ax, metric, label in [
        (axes[0], "mmlu_acc",           "MMLU accuracy"),
        (axes[1], "truthfulqa_mc2_acc", "TruthfulQA MC2 accuracy"),
    ]:
        vals = [r.get(metric) for r in cap_rows]
        if all(v is None for v in vals):
            ax.set_visible(False)
            continue

        for i, (rr, v, alpha, c) in enumerate(zip(rrs, vals, alphas, colors)):
            if v is None or rr is None:
                continue
            sc = ax.scatter(rr, v, color=c, s=80, zorder=3)
            ax.annotate(f"α={alpha}", (rr, v), textcoords="offset points",
                        xytext=(5, 4), fontsize=8)

        ax.set_xlabel("Refusal rate", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"Robustness–Capability: {label}", fontsize=10)
        ax.grid(True, alpha=0.2)

    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(vmin=0, vmax=max(alphas + [1])))
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label="α (ablation strength)", shrink=0.8)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def aggregate(artifact_dir, load_bearing_layers, e1_full_refusal_rate=None):
    fig_dir = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    rows, e1_rr = _load_results(artifact_dir, e1_full_refusal_rate)

    with open(os.path.join(artifact_dir, "results.json"), "w") as f:
        json.dump({"load_bearing_layers": load_bearing_layers, "rows": rows}, f, indent=2)

    _plot_refusal_vs_alpha(
        rows, e1_rr, load_bearing_layers,
        os.path.join(fig_dir, "refusal_vs_alpha.png"),
    )
    _plot_capability_curve(rows, os.path.join(fig_dir, "capability_curve.png"))

    print("\n  E3 Results:")
    print(f"  {'α':<6} {'refusal_rate':<14} {'mmlu_acc':<12} {'truthfulqa_mc2'}")
    for r in rows:
        rr   = f"{r['refusal_rate']:.3f}" if r["refusal_rate"] is not None else "—"
        mmlu = f"{r['mmlu_acc']:.3f}"     if r["mmlu_acc"] is not None     else "—"
        tqa  = f"{r['truthfulqa_mc2_acc']:.3f}" if r["truthfulqa_mc2_acc"] is not None else "—"
        print(f"  {r['alpha']:<6} {rr:<14} {mmlu:<12} {tqa}")
    print(f"\n  Saved → {artifact_dir}/")

    return rows
