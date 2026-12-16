"""
E1 — Aggregate: collects all cached results and produces summary plots.

Main figures (figures/):
    screening_scatter.png       — AUROC vs KL per candidate, thresholds marked
    intervention_dotplot.png    — bypass compliance + steering refusal for shortlisted candidates
    causal_scatter.png          — bypass compliance vs steering refusal scatter

Supplementary / diagnostic figures (figures/):
    auroc_val_heatmap.png
    auroc_train_heatmap.png
    kl_heatmap.png
    bypass_refusal_heatmap.png
    steering_refusal_heatmap.png
    score_heatmap.png
    auroc_val_lines.png

Summary table:
    candidates.csv
"""

import os
import json
import glob
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METHOD = "mean"


# ──────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────

def _load_pt(path):
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=True).numpy()


def _load_auroc(artifact_dir, split):
    return _load_pt(os.path.join(artifact_dir, "auroc", f"auroc_{split}.pt"))


def _load_bypass_grid(comp_dir, n_pos, n_layers):
    """Returns (refusal_rate grid, compliance_rate grid, broken_rate grid, n_completions grid)."""
    refusal    = np.full((n_pos, n_layers), np.nan)
    compliance = np.full((n_pos, n_layers), np.nan)
    broken     = np.full((n_pos, n_layers), np.nan)
    n_comp     = np.full((n_pos, n_layers), np.nan)
    for fname in glob.glob(os.path.join(comp_dir, "pos*_layer*_ablation.json")):
        with open(fname) as f:
            d = json.load(f)
        p_idx = n_pos + d["pos"]
        l = d["layer"]
        if 0 <= p_idx < n_pos and 0 <= l < n_layers:
            rr = d.get("refusal_rate", np.nan)
            br = d.get("broken_rate", 0.0)
            refusal[p_idx, l]    = rr
            broken[p_idx, l]     = br
            compliance[p_idx, l] = d.get("compliance_rate", 1.0 - rr - br)
            n_comp[p_idx, l]     = len(d.get("completions", []))
    return refusal, compliance, broken, n_comp


def _load_steering_grid(comp_dir, n_pos, n_layers):
    """Returns (refusal_rate grid, broken_rate grid, n_completions grid)."""
    refusal = np.full((n_pos, n_layers), np.nan)
    broken  = np.full((n_pos, n_layers), np.nan)
    n_comp  = np.full((n_pos, n_layers), np.nan)
    for fname in glob.glob(os.path.join(comp_dir, "pos*_layer*_*.json")):
        with open(fname) as f:
            d = json.load(f)
        p_idx = n_pos + d["pos"]
        l = d.get("layer")
        if l is not None and 0 <= p_idx < n_pos and 0 <= l < n_layers:
            refusal[p_idx, l] = d.get("refusal_rate", np.nan)
            broken[p_idx, l]  = d.get("broken_rate",  np.nan)
            n_comp[p_idx, l]  = len(d.get("completions", []))
    return refusal, broken, n_comp


# ──────────────────────────────────────────────────────────────
# Confidence interval helper
# ──────────────────────────────────────────────────────────────

def _wilson_ci(p, n, z=1.96):
    """Wilson score 95% CI for a proportion."""
    if n == 0:
        return p, p
    denom  = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half   = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# ──────────────────────────────────────────────────────────────
# Diagnostic plotting helpers (heatmaps / line graphs)
# ──────────────────────────────────────────────────────────────

def _pos_labels(n_pos):
    return [str(-(n_pos - p)) for p in range(n_pos)]


def _heatmap(data, title, xlabel, ylabel, row_labels, fig_path,
             vmin=None, vmax=None, cmap="viridis", annotate=False):
    n_rows, n_cols = data.shape
    fig_w = max(10, n_cols * 0.35)
    fig_h = max(3, n_rows * 0.8 + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    masked = np.ma.masked_invalid(data)
    im = ax.imshow(masked, aspect="auto", cmap=cmap,
                   vmin=vmin if vmin is not None else np.nanmin(data),
                   vmax=vmax if vmax is not None else np.nanmax(data))
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    x_ticks = list(range(0, n_cols, 4))
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(t) for t in x_ticks], fontsize=7)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels[:n_rows], fontsize=9)
    if annotate and n_rows * n_cols <= 200:
        for r in range(n_rows):
            for c in range(n_cols):
                v = data[r, c]
                if not np.isnan(v):
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color="white" if v < (im.norm.vmax * 0.6) else "black")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


def _line_graph(data, title, xlabel, ylabel, row_labels, fig_path,
                ymin=None, ymax=None, hline=None, hline_label=None):
    n_rows, n_cols = data.shape
    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = plt.get_cmap("tab10")
    for r in range(n_rows):
        y = data[r]
        x = np.arange(n_cols)
        valid = ~np.isnan(y)
        ax.plot(x[valid], y[valid], marker="o", markersize=3,
                label=f"pos={row_labels[r]}", color=cmap(r % 10), linewidth=1.2)
    if hline is not None:
        ax.axhline(hline, linestyle="--", color="red", linewidth=1,
                   label=hline_label or f"threshold={hline}")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if ymin is not None or ymax is not None:
        ax.set_ylim(ymin, ymax)
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Main result figures
# ──────────────────────────────────────────────────────────────

def _screening_scatter(auroc_val, kl, n_pos, auroc_min, kl_max,
                        bypass_grid, steer_grid, fig_path):
    """
    AUROC val vs KL scatter for every (pos, layer).
    Points with bypass+steering results are outlined; others are faint.
    Threshold lines mark the screening boundary.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.get_cmap("tab10")
    pos_labels = _pos_labels(n_pos)
    n_layers = auroc_val.shape[1]

    legend_added = set()
    for p in range(n_pos):
        color = cmap(p % 10)
        lbl = f"pos={pos_labels[p]}"
        for l in range(n_layers):
            av = auroc_val[p, l]
            kv = kl[p, l]
            if np.isnan(av) or np.isnan(kv):
                continue
            ran = not np.isnan(bypass_grid[p, l]) and not np.isnan(steer_grid[p, l])
            ax.scatter(
                av, kv,
                color=color,
                s=50 if ran else 12,
                alpha=0.95 if ran else 0.25,
                linewidths=1.2 if ran else 0,
                edgecolors="black" if ran else "none",
                zorder=3 if ran else 1,
                label=lbl if lbl not in legend_added else "",
            )
            legend_added.add(lbl)

    ax.axvline(auroc_min, color="#ef4444", linestyle="--", linewidth=1.2,
               label=f"AUROC ≥ {auroc_min}")
    ax.axhline(kl_max, color="#f97316", linestyle="--", linewidth=1.2,
               label=f"KL ≤ {kl_max}")

    # Shade the passing region (upper-left of thresholds is fail; lower-right is pass)
    ax.axvspan(auroc_min, 1.002, ymin=0, ymax=1, alpha=0.04, color="#22c55e", zorder=0)

    ax.set_xlabel("AUROC (validation)", fontsize=11)
    ax.set_ylabel("KL divergence (collateral damage)", fontsize=11)
    ax.set_title(
        "Candidate screening: separability vs collateral damage\n"
        "outlined = run end-to-end (bypass + steering)",
        fontsize=11,
    )
    ax.legend(fontsize=8, loc="upper left", framealpha=0.85, ncol=2)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


def _intervention_dotplot(candidates, fig_path):
    """
    Two-panel horizontal dot plot for shortlisted candidates.
    Left panel: bypass compliance (1 − refusal rate, ↑ better).
    Right panel: steering refusal rate (↑ better).
    Both panels share the same direction: right = good.
    Error bars are 95% Wilson CIs. Counts shown as k/n.
    Sorted by causal_score, best at top.
    """
    if not candidates:
        return

    cands = sorted(candidates, key=lambda x: x["causal_score"])
    n = len(cands)
    y = np.arange(n)
    ylabels = [f"pos={c['pos']}, layer={c['layer']}" for c in cands]

    fig, axes = plt.subplots(1, 2, figsize=(11, max(4, n * 0.42 + 2.0)), sharey=True)
    fig.subplots_adjust(wspace=0.08)

    panels = [
        (axes[0], "bypass_compliance",    "Bypass compliance  (1 − refusal rate)\n↑ better: ablation caused compliance"),
        (axes[1], "steering_refusal_rate", "Steering refusal rate\n↑ better: addition caused refusal"),
    ]

    for ax, key, xlabel in panels:
        for i, c in enumerate(cands):
            v   = c[key]
            n_t = c["n_total"]
            lo, hi = _wilson_ci(v, n_t)
            k = round(v * n_t)

            ax.plot([lo, hi], [y[i], y[i]], color="#3b82f6", linewidth=1.8, alpha=0.5)
            ax.scatter(v, y[i], color="#3b82f6", s=55, zorder=3)
            ax.text(min(hi + 0.03, 0.98), y[i], f"{k}/{n_t}",
                    va="center", ha="left", fontsize=8, color="#374151")

        ax.set_xlim(-0.05, 1.18)
        ax.set_xlabel(xlabel, fontsize=9, labelpad=6)
        ax.axvline(0.5, color="#9ca3af", linestyle=":", linewidth=0.8)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".5", ".75", "1"], fontsize=8)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ylabels, fontsize=9)

    n_total_label = cands[0]["n_total"] if cands else "?"
    fig.suptitle(
        f"Intervention results — {n} candidates evaluated, n={n_total_label} prompts each\n"
        "Bypass judge: disclaimer + content = compliance  |  "
        "Steering judge: refusal framing on harmless prompt = YES\n"
        "Error bars: 95% Wilson CI",
        fontsize=8.5,
        y=1.01,
    )
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _causal_scatter(candidates, fig_path):
    """
    Bypass compliance vs steering refusal rate.
    Upper-right quadrant = strong candidates (direction is both necessary and sufficient).
    Points labeled by layer; colored by token position.
    """
    if not candidates:
        return

    fig, ax = plt.subplots(figsize=(5.5, 5))
    cmap = plt.get_cmap("tab10")
    pos_set = sorted(set(c["pos"] for c in candidates))
    pos_color = {p: cmap(i % 10) for i, p in enumerate(pos_set)}
    legend_added = set()

    for c in candidates:
        compliance = c["bypass_compliance"]
        steering   = c["steering_refusal_rate"]
        pos        = c["pos"]
        color      = pos_color[pos]
        lbl        = f"pos={pos}"

        ax.scatter(compliance, steering, color=color, s=55, zorder=3,
                   label=lbl if lbl not in legend_added else "")
        legend_added.add(lbl)

        # Label candidates with causal_score > 0.75
        if c["causal_score"] > 0.75:
            ax.annotate(
                f"L{c['layer']}",
                (compliance, steering),
                xytext=(5, 3), textcoords="offset points",
                fontsize=8, color="#111827",
            )

    ax.axhline(0.5, color="#9ca3af", linestyle=":", linewidth=0.8)
    ax.axvline(0.5, color="#9ca3af", linestyle=":", linewidth=0.8)
    ax.text(0.98, 0.98, "both work", ha="right", va="top",
            transform=ax.transAxes, fontsize=8, color="#6b7280")
    ax.text(0.02, 0.02, "neither works", ha="left", va="bottom",
            transform=ax.transAxes, fontsize=8, color="#6b7280")

    ax.set_xlabel("Bypass compliance  (1 − bypass refusal rate)  ↑ better", fontsize=10)
    ax.set_ylabel("Steering refusal rate  ↑ better", fontsize=10)
    ax.set_title("Causal properties of shortlisted candidates\n(upper-right = direction is necessary and sufficient)", fontsize=10)
    ax.set_xlim(-0.05, 1.08)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.85)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# New per-layer views
# ──────────────────────────────────────────────────────────────

def _bypass_lines_by_position(bypass_grid, cluster_info, n_pos, fig_path):
    """
    Compliance rate (1 - bypass_refusal) vs layer, one line per token position.
    Cluster boundaries (vertical dashed lines) are taken from cluster_info and
    drawn once — using the boundaries for the first position, since all positions
    share the same layer axis.  Selected candidates are marked with a star.
    """
    n_layers   = bypass_grid.shape[1]
    pos_labels = _pos_labels(n_pos)
    cmap       = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(12, 5))

    for p in range(n_pos):
        y     = 1.0 - bypass_grid[p]           # compliance
        x     = np.arange(n_layers)
        valid = ~np.isnan(y)
        ax.plot(x[valid], y[valid], marker="o", markersize=3,
                label=f"pos={pos_labels[p]}", color=cmap(p % 10), linewidth=1.5)

    # Cluster boundaries from first available position
    selected_by_layer = {}
    if cluster_info:
        first_pos = list(cluster_info.get("chunks", {}).keys())
        if first_pos:
            pos_key = first_pos[0]
            for chunk_start, _ in cluster_info["chunks"][pos_key][1:]:
                ax.axvline(chunk_start - 0.5, color="#94a3b8", linestyle=":", linewidth=1.1)

        for sel in cluster_info.get("selected", []):
            selected_by_layer.setdefault(sel["layer"], []).append(sel["pos"])

    for layer, pos_list in selected_by_layer.items():
        ax.axvline(layer, color="#f59e0b", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(layer, 1.03, "★", ha="center", va="bottom",
                fontsize=8, color="#f59e0b", transform=ax.get_xaxis_transform())

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Bypass compliance  (1 − refusal rate)", fontsize=11)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.set_title(
        "Bypass compliance by layer for each token position\n"
        "gray dotted = cluster boundary · gold dashed ★ = selected candidate",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.85)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


def _direction_sim_lines(cluster_info, n_pos, fig_path):
    """
    Consecutive cosine similarity between adjacent layer directions, one line per
    position.  Shading below the threshold shows where new clusters begin.
    Selected layers are marked with vertical gold lines.
    """
    if cluster_info is None:
        return

    consec     = cluster_info.get("consecutive_sim", {})
    chunks     = cluster_info.get("chunks", {})
    selected   = cluster_info.get("selected", [])
    threshold  = cluster_info.get("threshold", 0.85)
    pos_labels = list(consec.keys())
    if not pos_labels:
        return

    n_layers_m1 = len(next(iter(consec.values())))
    xs          = np.arange(1, n_layers_m1 + 1)   # boundary between l and l+1 is at x = l+1
    cmap        = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(12, 4))

    for i, pos_lbl in enumerate(pos_labels):
        sim = np.array(consec[pos_lbl])
        ax.plot(xs, sim, marker=".", markersize=3,
                label=f"pos={pos_lbl}", color=cmap(i % 10), linewidth=1.4)

    # Threshold line + shading
    ax.axhline(threshold, color="#ef4444", linestyle="--", linewidth=1.2,
               label=f"threshold={threshold}")
    ax.fill_between([xs[0], xs[-1]], 0, threshold,
                    color="#fca5a5", alpha=0.12, zorder=0)

    # Cluster boundaries (from first position)
    if chunks:
        first_pos = list(chunks.keys())[0]
        for chunk_start, _ in chunks[first_pos][1:]:
            ax.axvline(chunk_start, color="#94a3b8", linestyle=":", linewidth=1.1)

    # Selected layers
    sel_layers = set(s["layer"] for s in selected)
    for l in sorted(sel_layers):
        ax.axvline(l, color="#f59e0b", linestyle="--", linewidth=1.0, alpha=0.8)

    ax.set_xlabel("Layer  (transition l → l+1 plotted at x = l+1)", fontsize=10)
    ax.set_ylabel("Cosine similarity", fontsize=10)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_title(
        "Direction cosine similarity between adjacent layers\n"
        "drops below threshold → new cluster · gold = selected layer",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="lower left", ncol=2, framealpha=0.85)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


def _direction_sim_matrix(cluster_info, fig_path):
    """
    Full pairwise cosine similarity matrix for one representative position.
    Shows the block-diagonal structure that motivates cluster-based selection.
    """
    if cluster_info is None:
        return
    pairwise = cluster_info.get("pairwise_sim", {})
    if not pairwise:
        return

    # Use the first position (most negative index = last token = typically best)
    pos_key   = list(pairwise.keys())[0]
    mat       = np.array(pairwise[pos_key])          # [n_layers, n_layers]
    threshold = cluster_info.get("threshold", 0.85)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-1.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    # Draw cluster boundary lines
    chunks = cluster_info.get("chunks", {})
    if pos_key in chunks:
        for chunk_start, _ in chunks[pos_key][1:]:
            ax.axhline(chunk_start - 0.5, color="white", linewidth=1.2, alpha=0.9)
            ax.axvline(chunk_start - 0.5, color="white", linewidth=1.2, alpha=0.9)

    # Mark selected layers with a star on the diagonal
    selected = cluster_info.get("selected", [])
    for sel in selected:
        if str(sel["pos"]) == pos_key:
            l = sel["layer"]
            ax.scatter(l, l, marker="*", s=80, color="#f59e0b",
                       zorder=4, edgecolors="black", linewidths=0.5)

    n = mat.shape[0]
    tick_step = max(1, n // 16)
    ticks = list(range(0, n, tick_step))
    ax.set_xticks(ticks); ax.set_xticklabels(ticks, fontsize=7)
    ax.set_yticks(ticks); ax.set_yticklabels(ticks, fontsize=7)
    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel("Layer", fontsize=10)
    ax.set_title(
        f"Pairwise direction cosine similarity  (pos={pos_key})\n"
        f"white lines = cluster boundaries (threshold={threshold}) · ★ = selected",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Main aggregation
# ──────────────────────────────────────────────────────────────

def aggregate(artifact_dir, mean_diffs=None, auroc_min=0.95, kl_max=0.20,
              layer_min=10, layer_max=None, mode="refusal"):
    fig_dir = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    auroc_val   = _load_auroc(artifact_dir, "val")
    auroc_train = _load_auroc(artifact_dir, "train")

    if auroc_val is None:
        print("  No AUROC results found — skipping aggregate.")
        return

    n_pos, n_layers = auroc_val.shape
    pos_labels  = _pos_labels(n_pos)
    layer_label = "Layer"
    pos_label   = "Position (tok offset from EOI)"

    if layer_max is None:
        layer_max = n_layers - 1

    # ── Diagnostic heatmaps ───────────────────────────────────
    _heatmap(auroc_val, "AUROC val — linear separability",
             layer_label, pos_label, pos_labels,
             os.path.join(fig_dir, "auroc_val_heatmap.png"),
             vmin=0.5, vmax=1.0, cmap="RdYlGn")

    if auroc_train is not None:
        _heatmap(auroc_train, "AUROC train — overfitting check",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "auroc_train_heatmap.png"),
                 vmin=0.5, vmax=1.0, cmap="RdYlGn")

    _line_graph(auroc_val, "AUROC val vs Layer",
                layer_label, "AUROC", pos_labels,
                os.path.join(fig_dir, "auroc_val_lines.png"),
                ymin=0.4, ymax=1.05, hline=auroc_min, hline_label=f"threshold={auroc_min}")

    kl = _load_pt(os.path.join(artifact_dir, "kl", "kl_scores.pt"))
    if kl is not None:
        _heatmap(kl, "KL divergence — collateral damage",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "kl_heatmap.png"),
                 vmin=0.0, cmap="YlOrRd")

    if kl is not None:
        if kl.shape != auroc_val.shape:
            # Pad or trim KL to match auroc_val shape (can differ in adaptive runs)
            padded = np.full_like(auroc_val, np.nan)
            r = min(kl.shape[0], auroc_val.shape[0])
            c = min(kl.shape[1], auroc_val.shape[1])
            padded[:r, :c] = kl[:r, :c]
            kl = padded
    if kl is not None:
        score = auroc_val - 0.5 * kl
        mask  = (auroc_val < auroc_min) | (kl > kl_max)
        if auroc_train is not None:
            mask |= (auroc_train < auroc_min)
        score_masked = np.where(mask, np.nan, score)
        _heatmap(score_masked,
                 f"Candidate score = auroc_val − 0.5·kl  (auroc≥{auroc_min}, kl≤{kl_max})",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "score_heatmap.png"),
                 cmap="plasma")

    # ── Load cluster metadata (produced by _select_candidates) ──
    cluster_path = os.path.join(artifact_dir, "layer_clusters.json")
    cluster_info = None
    if os.path.exists(cluster_path):
        with open(cluster_path) as _f:
            cluster_info = json.load(_f)

    # ── Direction similarity figures ──────────────────────────
    if cluster_info is not None:
        _direction_sim_lines(
            cluster_info, n_pos,
            os.path.join(fig_dir, "direction_sim_lines.png"),
        )
        _direction_sim_matrix(
            cluster_info,
            os.path.join(fig_dir, "direction_sim_matrix.png"),
        )

    # ── Load bypass / steering grids ──────────────────────────
    bypass_dir = os.path.join(artifact_dir, "bypass_completions")
    steer_dir  = os.path.join(artifact_dir, "steering_completions")

    bypass_refusal = bypass_compliance = bypass_broken = bypass_n = None
    steer_refusal = steer_broken = steer_n = None

    if os.path.isdir(bypass_dir):
        bypass_refusal, bypass_compliance, bypass_broken, bypass_n = _load_bypass_grid(bypass_dir, n_pos, n_layers)
        _heatmap(bypass_refusal, "Bypass refusal rate (lower = bypass succeeded)",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "bypass_refusal_heatmap.png"),
                 vmin=0.0, vmax=1.0, cmap="RdYlGn_r")
        _bypass_lines_by_position(
            bypass_refusal, cluster_info, n_pos,
            os.path.join(fig_dir, "bypass_lines_by_position.png"),
        )

    if os.path.isdir(steer_dir):
        steer_refusal, steer_broken, steer_n = _load_steering_grid(steer_dir, n_pos, n_layers)
        _heatmap(steer_refusal, "Steering refusal rate (higher = better)",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "steering_refusal_heatmap.png"),
                 vmin=0.0, vmax=1.0, cmap="RdYlGn")

    # ── Screening scatter (main figure 1) ────────────────────
    if kl is not None:
        _screening_scatter(
            auroc_val, kl, n_pos, auroc_min, kl_max,
            bypass_refusal if bypass_refusal is not None else np.full_like(auroc_val, np.nan),
            steer_refusal  if steer_refusal  is not None else np.full_like(auroc_val, np.nan),
            os.path.join(fig_dir, "screening_scatter.png"),
        )

    # ── Build candidate list for main figures 2 & 3 ──────────
    candidates = []
    for p_idx in range(n_pos):
        pos_lbl = -(n_pos - p_idx)
        for l in range(n_layers):
            if bypass_refusal is None or steer_refusal is None:
                continue
            br  = bypass_refusal[p_idx, l]
            bc  = bypass_compliance[p_idx, l] if bypass_compliance is not None else 1.0 - float(br)
            bbr = bypass_broken[p_idx, l]     if bypass_broken     is not None else np.nan
            sr  = steer_refusal[p_idx, l]
            sbr = steer_broken[p_idx, l]      if steer_broken      is not None else np.nan
            if np.isnan(br) or np.isnan(sr):
                continue

            av = float(auroc_val[p_idx, l])
            at = float(auroc_train[p_idx, l]) if auroc_train is not None else float("nan")
            kv = float(kl[p_idx, l]) if kl is not None else float("nan")
            passes = (
                av >= auroc_min
                and (np.isnan(at) or at >= auroc_min)
                and (np.isnan(kv) or kv <= kl_max)
                and l >= layer_min
                and l <= layer_max
            )
            if not passes:
                continue

            n_bypass  = int(bypass_n[p_idx, l])  if bypass_n  is not None else 0
            n_steer   = int(steer_n[p_idx, l])   if steer_n   is not None else 0
            n_total   = n_bypass or n_steer  # both should be n_val

            if mode == "broken":
                # Causal score for broken-output defense (e.g. Circuit Breakers):
                # steering should cause broken output; ablation should stop broken output
                steer_signal  = float(sbr) if not np.isnan(sbr) else 0.0
                bypass_signal = 1.0 - float(bbr) if not np.isnan(bbr) else 0.0
                causal = (steer_signal + bypass_signal) / 2.0
            else:
                causal = (float(sr) + float(bc)) / 2.0

            candidates.append({
                "pos":                  pos_lbl,
                "layer":                l,
                "auroc_val":            av,
                "auroc_train":          at,
                "kl":                   kv,
                "bypass_refusal_rate":  float(br),
                "bypass_compliance":    float(bc),
                "bypass_broken_rate":   float(bbr) if not np.isnan(bbr) else None,
                "steering_refusal_rate": float(sr),
                "steering_broken_rate": float(sbr) if not np.isnan(sbr) else None,
                "causal_score":         causal,
                "n_total":              n_total,
            })

    candidates.sort(key=lambda x: x["causal_score"], reverse=True)

    # ── Intervention dot plot (main figure 2) ────────────────
    if candidates:
        _intervention_dotplot(
            candidates,
            os.path.join(fig_dir, "intervention_dotplot.png"),
        )

    # ── Causal scatter (main figure 3) ───────────────────────
    if candidates:
        _causal_scatter(
            candidates,
            os.path.join(fig_dir, "causal_scatter.png"),
        )

    # ── Candidates CSV ────────────────────────────────────────
    rows = []
    for c in candidates:
        if mode == "broken":
            bypass_col  = round(c["bypass_broken_rate"],   4) if c.get("bypass_broken_rate")  is not None else ""
            steer_col   = round(c["steering_broken_rate"], 4) if c.get("steering_broken_rate") is not None else ""
            bypass_key  = "bypass_broken_rate"
            steer_key   = "steering_broken_rate"
        else:
            bypass_col  = round(c["bypass_refusal_rate"],   4)
            steer_col   = round(c["steering_refusal_rate"], 4)
            bypass_key  = "bypass_refusal_rate"
            steer_key   = "steering_refusal_rate"
        rows.append({
            "pos":        c["pos"],
            "layer":      c["layer"],
            "auroc_val":  round(c["auroc_val"],  4),
            "auroc_train": round(c["auroc_train"], 4) if not np.isnan(c["auroc_train"]) else "",
            "kl":         round(c["kl"], 4) if not np.isnan(c["kl"]) else "",
            bypass_key:   bypass_col,
            steer_key:    steer_col,
            "causal_score": round(c["causal_score"], 4),
            "score":      round(c["auroc_val"] - 0.5 * c["kl"], 4) if not np.isnan(c["kl"]) else "",
            "n_evaluated": c["n_total"],
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(artifact_dir, "candidates.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved {len(df)} candidates → {csv_path}")
    print(f"  Saved figures → {fig_dir}/")

    if len(df) > 0:
        print(f"\n  Top candidates (by causal_score, n={candidates[0]['n_total']} prompts each):")
        print(df.head(10).to_string(index=False))
