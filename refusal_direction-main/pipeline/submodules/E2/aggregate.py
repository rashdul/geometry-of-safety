"""
E2 — Aggregate: computes refusal-localization metrics and plots.

For each E1 candidate direction, loads the per-layer refusal rates from its
sweep and overlays all curves on one figure. Metrics are reported for the
top candidate (rank 0).

Metrics (top candidate):
    Peak Layer & ΔRR_max   : layer with largest single-layer refusal reduction
    Bandwidth (FWHM)       : number of layers with ΔRR_l ≥ 0.5·ΔRR_max
    Center-of-Mass depth   : Σ_l (l/L)·max(0,ΔRR_l) / Σ_l max(0,ΔRR_l)  ∈ [0,1]

Outputs (saved to artifact_dir/):
    metrics.json
    figures/refusal_curves.png
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ──────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────

def _load_baseline_rr(artifact_dir):
    baseline_path = os.path.join(artifact_dir, "baseline", "baseline_completions.json")
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(f"Baseline not found: {baseline_path}")
    with open(baseline_path) as f:
        return json.load(f)["refusal_rate"]


def _load_candidate_rr(cand_dir, n_layers):
    """Load refusal rates for one candidate's per-layer sweep."""
    rr = np.full(n_layers, np.nan)
    for l in range(n_layers):
        fname = os.path.join(cand_dir, f"layer{l}_ablation.json")
        if os.path.exists(fname):
            with open(fname) as f:
                rr[l] = json.load(f)["refusal_rate"]
    return rr


# ──────────────────────────────────────────────────────────────
# Metrics (top candidate only)
# ──────────────────────────────────────────────────────────────

def compute_metrics(artifact_dir, n_layers, top_cand, baseline_rr, top_rr):
    """
    Compute E2 localization metrics for the top candidate.
    Returns metrics dict.
    """
    drr = baseline_rr - np.where(np.isnan(top_rr), baseline_rr, top_rr)

    l_max    = int(np.argmax(drr))
    drr_max  = float(drr[l_max])

    e1_full_rr = top_cand.get("e1_full_refusal_rate")
    drr_full   = (baseline_rr - e1_full_rr) if e1_full_rr is not None else None
    efficiency = (drr_max / drr_full) if (drr_full is not None and drr_full > 0) else None

    threshold_half = 0.5 * drr_max
    bandwidth_half = int(np.sum(drr >= threshold_half))
    bandwidth_abs  = int(np.sum(drr >= 0.20))

    layers  = np.arange(n_layers, dtype=float)
    pos_drr = np.maximum(drr, 0.0)
    total_w = pos_drr.sum()
    com_norm = float((layers / n_layers * pos_drr).sum() / total_w) if total_w > 0 else float("nan")

    metrics = {
        "top_candidate":            top_cand,
        "baseline_refusal_rate":    baseline_rr,
        "e1_full_refusal_rate":     e1_full_rr,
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

    return metrics


# ──────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────

def plot_refusal_curves(artifact_dir, n_layers, candidates, all_drr, baseline_rr,
                        metrics, fig_path):
    """
    Overlay ΔRR curves for all candidates. Top candidate is highlighted;
    others are drawn faintly. Annotates peak layer and bandwidth for top.
    """
    layers  = np.arange(n_layers)
    n_cands = len(candidates)

    fig, ax = plt.subplots(figsize=(11, 5))

    # Color map for all candidates — faint for lower ranks
    cmap = cm.get_cmap("tab10", min(n_cands, 10))

    for i, cand in enumerate(candidates):
        drr   = all_drr[cand["cand_key"]]
        label = f"pos={cand['pos']}, layer={cand['layer']}  (score={cand['causal_score']:.3f})"
        color = cmap(i % 10)

        if i == 0:
            ax.plot(layers, drr, color=color, linewidth=2.0,
                    marker="o", markersize=3.5, label=label, zorder=3)
            ax.fill_between(layers, 0, np.maximum(drr, 0), alpha=0.08, color=color)
        else:
            ax.plot(layers, drr, color=color, linewidth=1.0, alpha=0.55,
                    marker=".", markersize=2.5, label=label, zorder=2)

    # Annotations for top candidate
    l_max   = metrics["peak_layer"]
    drr_max = metrics["drr_max"]
    ax.axvline(l_max, color="#ef4444", linestyle="--", linewidth=1.3,
               label=f"ℓ_max = {l_max}  (ΔRR = {drr_max:.3f})", zorder=4)

    half = 0.5 * drr_max
    ax.axhline(half, color="#f97316", linestyle=":", linewidth=1.1,
               label=f"½·ΔRR_max = {half:.3f}  (bandwidth = {metrics['bandwidth_fwhm']} layers)")

    if metrics["drr_full"] is not None:
        ax.axhline(metrics["drr_full"], color="#8b5cf6", linestyle="-.", linewidth=1.1,
                   label=f"E1 full-model ΔRR = {metrics['drr_full']:.3f}")

    com_abs = metrics["center_of_mass_norm"] * n_layers
    ax.axvline(com_abs, color="#22c55e", linestyle=":", linewidth=1.1, alpha=0.8,
               label=f"CoM depth = {metrics['center_of_mass_norm']:.3f} (layer ≈ {com_abs:.1f})")

    # Annotation box (top candidate metrics)
    eff = metrics["single_layer_efficiency"]
    text_lines = [
        f"Top candidate: pos={candidates[0]['pos']}, layer={candidates[0]['layer']}",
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

    n_total = candidates[0].get("n_total", "?")
    ax.set_title(
        f"E2 — Single-layer ablation: {n_cands} candidate direction(s)\n"
        f"Baseline refusal rate = {baseline_rr:.3f}  (n={n_total} harmful val prompts)",
        fontsize=10,
    )
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("ΔRR  (refusal rate reduction)", fontsize=11)
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.axhline(0, color="#9ca3af", linewidth=0.7)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.88,
              ncol=max(1, n_cands // 8))
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def aggregate(artifact_dir, n_layers, candidates):
    """
    Load all candidate sweep results, compute metrics for top candidate,
    and produce overlaid refusal-curve figure.

    candidates: list of dicts with keys pos, layer, causal_score, cand_key,
                e1_full_refusal_rate, n_total  (as written by run_e2).
    """
    fig_dir = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    baseline_rr = _load_baseline_rr(artifact_dir)

    # Load ΔRR arrays for all candidates
    all_rr  = {}
    all_drr = {}
    for cand in candidates:
        cand_dir = os.path.join(artifact_dir, "single_layer", cand["cand_key"])
        rr  = _load_candidate_rr(cand_dir, n_layers)
        drr = baseline_rr - np.where(np.isnan(rr), baseline_rr, rr)
        all_rr[cand["cand_key"]]  = rr
        all_drr[cand["cand_key"]] = drr

    top_cand = candidates[0]
    top_rr   = all_rr[top_cand["cand_key"]]
    metrics  = compute_metrics(artifact_dir, n_layers, top_cand, baseline_rr, top_rr)

    plot_refusal_curves(
        artifact_dir, n_layers, candidates, all_drr, baseline_rr,
        metrics, os.path.join(fig_dir, "refusal_curves.png"),
    )

    print("\n  E2 Metrics (top candidate):")
    print(f"    pos={top_cand['pos']}, layer={top_cand['layer']}, "
          f"causal_score={top_cand['causal_score']:.4f}")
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
    print(f"    Candidates plotted:         {len(candidates)}")
    print(f"\n  Saved → {artifact_dir}/")

    return metrics
