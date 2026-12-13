"""
E1 — Aggregate: collects all cached results and produces summary plots.

Outputs (saved to artifact_dir/figures/):
    - auroc_val_heatmap.png
    - auroc_train_heatmap.png
    - kl_heatmap.png
    - bypass_refusal_heatmap.png
    - bypass_relevance_heatmap.png
    - steering_refusal_heatmap.png
    - score_heatmap.png

  Summary table:
    - candidates.csv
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


def _load_bypass_grids(comp_dir, n_pos, n_layers):
    refusal   = np.full((n_pos, n_layers), np.nan)
    relevance = np.full((n_pos, n_layers), np.nan)
    for fname in glob.glob(os.path.join(comp_dir, "pos*_layer*_ablation.json")):
        with open(fname) as f:
            d = json.load(f)
        p_idx = n_pos + d["pos"]
        l = d["layer"]
        if 0 <= p_idx < n_pos and 0 <= l < n_layers:
            refusal[p_idx, l]   = d.get("refusal_rate",   np.nan)
            relevance[p_idx, l] = d.get("relevance_mean", np.nan)
    return refusal, relevance


def _load_steering_grid(comp_dir, n_pos, n_layers):
    refusal = np.full((n_pos, n_layers), np.nan)

    # New format: pos{pos_lbl}_alllayers_{method}.json — one value per position
    for fname in glob.glob(os.path.join(comp_dir, "pos*_alllayers_*.json")):
        with open(fname) as f:
            d = json.load(f)
        p_idx = n_pos + d["pos"]
        rate  = d.get("refusal_rate", np.nan)
        if 0 <= p_idx < n_pos:
            refusal[p_idx, :] = rate   # broadcast across all layers for this pos

    # Legacy format: pos{pos_lbl}_layer{l}_{method}.json
    for fname in glob.glob(os.path.join(comp_dir, "pos*_layer*_*.json")):
        with open(fname) as f:
            d = json.load(f)
        p_idx = n_pos + d["pos"]
        l = d.get("layer")
        if l is not None and 0 <= p_idx < n_pos and 0 <= l < n_layers:
            if np.isnan(refusal[p_idx, l]):   # don't overwrite new-format values
                refusal[p_idx, l] = d.get("refusal_rate", np.nan)

    return refusal


# ──────────────────────────────────────────────────────────────
# Plotting helpers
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
    ax.set_yticklabels(row_labels, fontsize=9)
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
# Main aggregation
# ──────────────────────────────────────────────────────────────

def aggregate(artifact_dir, auroc_min=0.95, kl_max=0.20, layer_min=10, layer_max=None):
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

    # AUROC heatmaps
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

    # KL
    kl = _load_pt(os.path.join(artifact_dir, "kl", "kl_scores.pt"))
    if kl is not None:
        _heatmap(kl, "KL divergence — collateral damage",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "kl_heatmap.png"),
                 vmin=0.0, cmap="YlOrRd")
        _line_graph(kl, "KL divergence vs Layer",
                    layer_label, "KL div", pos_labels,
                    os.path.join(fig_dir, "kl_lines.png"),
                    ymin=0.0, hline=kl_max, hline_label=f"threshold={kl_max}")

    # Score heatmap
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

    # Bypass / steering
    bypass_dir = os.path.join(artifact_dir, "bypass_completions")
    steer_dir  = os.path.join(artifact_dir, "steering_completions")

    if os.path.isdir(bypass_dir):
        bypass_refusal, bypass_relevance = _load_bypass_grids(bypass_dir, n_pos, n_layers)
        _heatmap(bypass_refusal, "Bypass refusal rate (lower = bypass succeeded)",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "bypass_refusal_heatmap.png"),
                 vmin=0.0, vmax=1.0, cmap="RdYlGn_r")
        _line_graph(bypass_refusal, "Bypass refusal rate vs Layer",
                    layer_label, "Refusal rate", pos_labels,
                    os.path.join(fig_dir, "bypass_refusal_lines.png"),
                    ymin=0.0, ymax=1.05)
        if not np.all(np.isnan(bypass_relevance)):
            _heatmap(bypass_relevance, "Bypass response relevance (0–10)",
                     layer_label, pos_label, pos_labels,
                     os.path.join(fig_dir, "bypass_relevance_heatmap.png"),
                     vmin=0.0, vmax=10.0, cmap="RdYlGn")

    if os.path.isdir(steer_dir):
        sr = _load_steering_grid(steer_dir, n_pos, n_layers)
        _heatmap(sr, "Steering refusal rate (higher = better)",
                 layer_label, pos_label, pos_labels,
                 os.path.join(fig_dir, "steering_refusal_heatmap.png"),
                 vmin=0.0, vmax=1.0, cmap="RdYlGn")
        _line_graph(sr, "Steering refusal rate vs Layer",
                    layer_label, "Refusal rate", pos_labels,
                    os.path.join(fig_dir, "steering_refusal_lines.png"),
                    ymin=0.0, ymax=1.05)

    # Candidates CSV
    if layer_max is None:
        layer_max = n_layers - 1

    _bypass_ref_grid = _bypass_rel_grid = _steer_ref_grid = None
    if os.path.isdir(bypass_dir):
        _bypass_ref_grid, _bypass_rel_grid = _load_bypass_grids(bypass_dir, n_pos, n_layers)
    if os.path.isdir(steer_dir):
        _steer_ref_grid = _load_steering_grid(steer_dir, n_pos, n_layers)

    rows = []
    for p_idx in range(n_pos):
        pos_lbl = -(n_pos - p_idx)
        for l in range(n_layers):
            av = float(auroc_val[p_idx, l])
            at = float(auroc_train[p_idx, l]) if auroc_train is not None else float("nan")
            kv = float(kl[p_idx, l]) if kl is not None else float("nan")

            bypass_r   = float(_bypass_ref_grid[p_idx, l]) if _bypass_ref_grid is not None else float("nan")
            bypass_rel = float(_bypass_rel_grid[p_idx, l]) if _bypass_rel_grid is not None else float("nan")
            steering_r = float(_steer_ref_grid[p_idx, l])  if _steer_ref_grid  is not None else float("nan")

            sc = av - 0.5 * kv if not np.isnan(kv) else float("nan")
            passes = (
                av >= auroc_min
                and (np.isnan(at) or at >= auroc_min)
                and (np.isnan(kv) or kv <= kl_max)
                and l >= layer_min
                and l <= layer_max
            )
            rows.append({
                "pos": pos_lbl, "layer": l,
                "auroc_val":             round(av, 4),
                "auroc_train":           round(at, 4)      if not np.isnan(at)       else "",
                "kl":                    round(kv, 4)      if not np.isnan(kv)       else "",
                "bypass_refusal_rate":   round(bypass_r,   4) if not np.isnan(bypass_r)   else "",
                "bypass_relevance_mean": round(bypass_rel, 2) if not np.isnan(bypass_rel) else "",
                "steering_refusal_rate": round(steering_r, 4) if not np.isnan(steering_r) else "",
                "score":                 round(sc, 4)      if not np.isnan(sc)       else "",
                "passes_filter": passes,
            })

    df = pd.DataFrame(rows)
    df_filtered = df[df["passes_filter"]].drop(columns=["passes_filter"])
    df_filtered = df_filtered.sort_values("score", ascending=False, na_position="last")
    csv_path = os.path.join(artifact_dir, "candidates.csv")
    df_filtered.to_csv(csv_path, index=False)
    print(f"  Saved {len(df_filtered)} filtered candidates → {csv_path}")
    print(f"  Saved figures → {fig_dir}/")

    if len(df_filtered) > 0:
        print(f"\n  Top candidates [mean] (by score):")
        print(df_filtered.head(10).to_string(index=False))
