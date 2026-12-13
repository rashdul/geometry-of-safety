"""
E2 — Aggregate: computes refusal-localization metrics and plots.

Metrics:
    Peak Layer & ΔRR_max   : layer with largest single-layer refusal reduction;
                              compared to E1 full-model ablation drop
    Bandwidth (FWHM)       : number of layers with ΔRR_l ≥ 0.5·ΔRR_max
    Center-of-Mass depth   : Σ_l (l/L)·max(0,ΔRR_l) / Σ_l max(0,ΔRR_l)  ∈ [0,1]

Outputs (saved to artifact_dir/):
    metrics.json
    figures/refusal_curve.png
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────

def _load_refusal_rates(artifact_dir, n_layers):
    """Return (baseline_rr, rr_per_layer array[n_layers])."""
    baseline_path = os.path.join(artifact_dir, "baseline", "baseline_completions.json")
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(f"Baseline not found: {baseline_path}")
    with open(baseline_path) as f:
        baseline_rr = json.load(f)["refusal_rate"]

    rr = np.full(n_layers, np.nan)
    single_dir = os.path.join(artifact_dir, "single_layer")
    for l in range(n_layers):
        fname = os.path.join(single_dir, f"layer{l}_ablation.json")
        if os.path.exists(fname):
            with open(fname) as f:
                rr[l] = json.load(f)["refusal_rate"]

    return baseline_rr, rr


# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────

def compute_metrics(artifact_dir, n_layers, e1_full_refusal_rate=None):
    """
    Compute the three E2 localization metrics.
    Returns (metrics dict, rr array, drr array).
    """
    baseline_rr, rr = _load_refusal_rates(artifact_dir, n_layers)

    # ΔRR_l = baseline − single_layer_rr  (positive = refusal reduced)
    drr = baseline_rr - np.where(np.isnan(rr), baseline_rr, rr)

    # 1. Peak layer
    l_max   = int(np.argmax(drr))
    drr_max = float(drr[l_max])

    drr_full   = (baseline_rr - e1_full_refusal_rate) if e1_full_refusal_rate is not None else None
    efficiency = (drr_max / drr_full) if (drr_full is not None and drr_full > 0) else None

    # 2. Bandwidth (FWHM = layers with ΔRR >= 0.5 * ΔRR_max)
    threshold_half = 0.5 * drr_max
    bandwidth_half = int(np.sum(drr >= threshold_half))
    bandwidth_abs  = int(np.sum(drr >= 0.20))

    # 3. Center-of-mass depth
    layers   = np.arange(n_layers, dtype=float)
    pos_drr  = np.maximum(drr, 0.0)
    total_w  = pos_drr.sum()
    com_norm = float((layers / n_layers * pos_drr).sum() / total_w) if total_w > 0 else float("nan")

    metrics = {
        "baseline_refusal_rate":    baseline_rr,
        "e1_full_refusal_rate":     e1_full_refusal_rate,
        "drr_full":                 drr_full,
        "peak_layer":               l_max,
        "drr_max":                  drr_max,
        "single_layer_efficiency":  efficiency,
        "bandwidth_fwhm":           bandwidth_half,
        "bandwidth_abs20":          bandwidth_abs,
        "center_of_mass_norm":      com_norm,
        "n_layers":                 n_layers,
    }

    with open(os.path.join(artifact_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics, rr, drr


# ──────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────

def plot_refusal_curve(metrics, rr, drr, source_candidate, fig_path):
    """
    Per-layer ΔRR curve annotated with the three localization metrics.
    """
    n_layers = metrics["n_layers"]
    layers   = np.arange(n_layers)
    l_max    = metrics["peak_layer"]
    drr_max  = metrics["drr_max"]

    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Main curve
    ax.plot(layers, drr, color="#3b82f6", linewidth=1.8,
            marker="o", markersize=3.5, label="ΔRR (single-layer ablation)")
    ax.fill_between(layers, 0, np.maximum(drr, 0), alpha=0.08, color="#3b82f6")

    # Peak layer
    ax.axvline(l_max, color="#ef4444", linestyle="--", linewidth=1.3,
               label=f"ℓ_max = {l_max}  (ΔRR = {drr_max:.3f})")

    # FWHM threshold
    half = 0.5 * drr_max
    ax.axhline(half, color="#f97316", linestyle=":", linewidth=1.1,
               label=f"½·ΔRR_max = {half:.3f}  (bandwidth = {metrics['bandwidth_fwhm']} layers)")

    # E1 full-model reference
    if metrics["drr_full"] is not None:
        ax.axhline(metrics["drr_full"], color="#8b5cf6", linestyle="-.", linewidth=1.1,
                   label=f"E1 full-model ΔRR = {metrics['drr_full']:.3f}")

    # Center-of-mass marker
    com_abs = metrics["center_of_mass_norm"] * n_layers
    ax.axvline(com_abs, color="#22c55e", linestyle=":", linewidth=1.1, alpha=0.8,
               label=f"CoM depth = {metrics['center_of_mass_norm']:.3f} (layer ≈ {com_abs:.1f})")

    # Annotation box
    eff = metrics["single_layer_efficiency"]
    text_lines = [
        f"ℓ_max = {l_max}",
        f"ΔRR_max = {drr_max:.3f}",
        f"Bandwidth (FWHM) = {metrics['bandwidth_fwhm']} layers",
        f"CoM depth = {metrics['center_of_mass_norm']:.3f}",
    ]
    if eff is not None:
        text_lines.append(f"Single-layer efficiency = {eff:.1%}")
    ax.text(0.98, 0.97, "\n".join(text_lines),
            transform=ax.transAxes, va="top", ha="right", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.88, edgecolor="#d1d5db"))

    pos_lbl = source_candidate["pos"]
    l_cand  = source_candidate["layer"]
    n_total = source_candidate.get("n_total", 36)
    ax.set_title(
        f"E2 — Single-layer ablation: direction from E1 candidate (pos={pos_lbl}, layer={l_cand})\n"
        f"Baseline refusal rate = {metrics['baseline_refusal_rate']:.3f}  "
        f"(n={n_total} harmful prompts, each step ≈ {1/n_total:.3f})",
        fontsize=10,
    )
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("ΔRR  (refusal rate reduction)", fontsize=11)
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.axhline(0, color="#9ca3af", linewidth=0.7)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.88)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def aggregate(artifact_dir, n_layers, source_candidate, e1_full_refusal_rate=None):
    fig_dir = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    metrics, rr, drr = compute_metrics(artifact_dir, n_layers, e1_full_refusal_rate)

    plot_refusal_curve(
        metrics, rr, drr, source_candidate,
        os.path.join(fig_dir, "refusal_curve.png"),
    )

    print("\n  E2 Metrics:")
    print(f"    Baseline refusal rate:      {metrics['baseline_refusal_rate']:.3f}")
    if metrics["e1_full_refusal_rate"] is not None:
        print(f"    E1 full-model refusal rate: {metrics['e1_full_refusal_rate']:.3f}")
        print(f"    E1 full-model ΔRR:          {metrics['drr_full']:.3f}")
    print(f"    Peak layer (ℓ_max):         {metrics['peak_layer']}")
    print(f"    ΔRR_max:                    {metrics['drr_max']:.3f}")
    if metrics["single_layer_efficiency"] is not None:
        print(f"    Single-layer efficiency:    {metrics['single_layer_efficiency']:.1%} of full-model")
    print(f"    Bandwidth (FWHM):           {metrics['bandwidth_fwhm']} layers")
    print(f"    Bandwidth (ΔRR ≥ 0.20):     {metrics['bandwidth_abs20']} layers")
    print(f"    Center-of-mass depth:       {metrics['center_of_mass_norm']:.3f} (normalized)")
    print(f"\n  Saved → {artifact_dir}/")

    return metrics
