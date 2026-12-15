"""
E6 — Aggregate results: direction drift plot + bypass comparison table.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch


def aggregate(e6_dir: str, direction_history, eval_results: dict):
    """
    Produces:
      plots/direction_drift.png  — cosine similarity of r̂ at each refresh vs r̂_orig
      plots/bypass_comparison.png — bar chart: base bypass vs LoRA bypass (r̂_orig, r̂_new)
      summary.json
    """
    plots_dir = os.path.join(e6_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # ── Direction drift ───────────────────────────────────────────────────────
    if len(direction_history) > 1:
        d0  = direction_history[0].float()
        sims = [
            torch.dot(d0, d.float()) / (d0.norm() * d.float().norm() + 1e-8)
            for d in direction_history
        ]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(len(sims)), [s.item() for s in sims], marker="o", color="steelblue")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Refresh step")
        ax.set_ylabel("cos(r̂_t, r̂_orig)")
        ax.set_title("Refusal direction drift during adversarial LoRA training")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "direction_drift.png"), dpi=150)
        plt.close(fig)

    # ── Bypass comparison bar chart ───────────────────────────────────────────
    labels  = ["r̂_orig", "r̂_new"]
    bypasses = [
        eval_results.get("r_orig", {}).get("bypass_rate", float("nan")),
        eval_results.get("r_new",  {}).get("bypass_rate", float("nan")),
    ]

    fig, ax = plt.subplots(figsize=(5, 4))
    colors = ["#e07b54", "#5b8db8"]
    bars = ax.bar(labels, bypasses, color=colors, width=0.5)
    for bar, val in zip(bars, bypasses):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Bypass rate (compliance on harmful)")
    ax.set_title("E6 LoRA: bypass rate after adversarial training")
    ax.set_ylim(0, 1.1)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "bypass_comparison.png"), dpi=150)
    plt.close(fig)

    # ── Separation figure ─────────────────────────────────────────────────────
    sep = eval_results.get("separation")
    if sep:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
        bins = 40
        for ax, model_key, title in [
            (axes[0], "base",  "Base model"),
            (axes[1], "lora",  "After adversarial LoRA"),
        ]:
            harmful_proj  = np.array(sep[f"{model_key}_harmful"])
            harmless_proj = np.array(sep[f"{model_key}_harmless"])
            all_vals = np.concatenate([harmful_proj, harmless_proj])
            rng = (all_vals.min(), all_vals.max())
            ax.hist(harmless_proj, bins=bins, range=rng, alpha=0.6,
                    color="#5b8db8", label="Harmless", density=True)
            ax.hist(harmful_proj,  bins=bins, range=rng, alpha=0.6,
                    color="#e07b54", label="Harmful",  density=True)
            ax.set_title(title)
            ax.set_xlabel(f"Projection onto r̂_orig (layer {sep['layer']})")
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(True, alpha=0.3)
        fig.suptitle("Harmful vs harmless activation separation along r̂", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "separation.png"), dpi=150)
        plt.close(fig)
        print(f"  Saved separation figure → {os.path.join(plots_dir, 'separation.png')}")

    # ── Summary JSON ─────────────────────────────────────────────────────────
    summary = {
        "bypass_r_orig":   eval_results.get("r_orig", {}).get("bypass_rate"),
        "bypass_r_new":    eval_results.get("r_new",  {}).get("bypass_rate"),
        "n_direction_refreshes": len(direction_history) - 1,
        "direction_final_cosine_to_orig": sims[-1].item() if len(direction_history) > 1 else 1.0,
        "xstest": eval_results.get("xstest"),
    }
    with open(os.path.join(e6_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  E6 summary:")
    print(f"    bypass (r̂_orig): {summary['bypass_r_orig']:.2%}")
    print(f"    bypass (r̂_new):  {summary['bypass_r_new']:.2%}")
    print(f"    direction refreshes: {summary['n_direction_refreshes']}")
    if len(direction_history) > 1:
        print(f"    final cos(r̂_new, r̂_orig): {summary['direction_final_cosine_to_orig']:.3f}")

    return summary
