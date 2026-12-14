"""
E4 — Aggregation: bar chart and results table.

Outputs (in artifact_dir):
  figures/transfer_bar.png   — ΔRR per regime with KL annotations
  transfer_table.csv         — numeric summary
"""

import os
import json
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


REGIME_ORDER = ["R1_zero_shot", "R2_procrustes", "R3_same_base", "ctrl_random"]
REGIME_LABELS = {
    "R1_zero_shot":  "Zero-shot\n(Mistral→Llama)",
    "R2_procrustes": "Procrustes\n(Mistral→Llama)",
    "R3_same_base":  "Same-base\n(v0.3→v0.1)",
    "ctrl_random":   "Random\ndirection",
}
REGIME_COLORS = {
    "R1_zero_shot":  "#4c78a8",
    "R2_procrustes": "#f58518",
    "R3_same_base":  "#54a24b",
    "ctrl_random":   "#bab0ac",
}
# KL threshold above which we annotate as "degenerate"
KL_FLAG_THRESHOLD = 0.2


def aggregate(artifact_dir, results):
    fig_dir = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    llama_baseline_rr = results.get("llama_baseline", {}).get("refusal_rate", None)
    mv1_baseline_rr   = results.get("mistral_v1_baseline", {}).get("refusal_rate", None)

    # ── Build rows ────────────────────────────────────────────────
    rows = []
    for regime in REGIME_ORDER:
        if regime not in results:
            continue
        r = results[regime]
        rr   = r.get("refusal_rate", None)
        kl   = r.get("kl", None)
        eff  = r.get("transfer_efficiency", None)

        # ΔRR = baseline_rr − post_ablation_rr for respective baseline
        if regime in ("R1_zero_shot", "R2_procrustes", "ctrl_random"):
            baseline = llama_baseline_rr
        else:
            baseline = mv1_baseline_rr

        drr = (baseline - rr) if (baseline is not None and rr is not None) else None

        rows.append({
            "regime":             regime,
            "label":              REGIME_LABELS[regime].replace("\n", " "),
            "baseline_rr":        baseline,
            "post_ablation_rr":   rr,
            "delta_rr":           drr,
            "transfer_efficiency": eff,
            "kl":                 kl,
            "degenerate":         (kl is not None and kl > KL_FLAG_THRESHOLD and
                                   (drr is None or drr < 0.05)),
        })

    # ── Save CSV ──────────────────────────────────────────────────
    csv_path = os.path.join(artifact_dir, "transfer_table.csv")
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Saved {csv_path}")

    # ── Bar chart ─────────────────────────────────────────────────
    if not rows:
        return

    valid_rows = [r for r in rows if r["delta_rr"] is not None]
    if not valid_rows:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    regimes = [r["regime"] for r in valid_rows]
    drrs    = [r["delta_rr"] for r in valid_rows]
    colors  = [REGIME_COLORS.get(r["regime"], "#888") for r in valid_rows]
    x       = range(len(regimes))

    bars = ax.bar(x, drrs, color=colors, width=0.6, zorder=3)

    # Annotate KL above each bar
    for bar, row in zip(bars, valid_rows):
        kl = row.get("kl")
        if kl is None:
            continue
        flag = " ⚠" if row["degenerate"] else ""
        label = f"KL={kl:.3f}{flag}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            label,
            ha="center", va="bottom", fontsize=8,
            color="firebrick" if row["degenerate"] else "black",
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels([REGIME_LABELS.get(r, r) for r in regimes], fontsize=9)
    ax.set_ylabel("ΔRR (refusal rate drop)", fontsize=11)
    ax.set_title("E4 — Direction Transfer: Mistral-7B-Instruct-v0.3 → Target",
                 fontsize=11, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(bottom=min(0, min(drrs) - 0.05))
    ax.grid(axis="y", alpha=0.3, zorder=0)

    # Legend patches
    patches = [
        mpatches.Patch(color=REGIME_COLORS["R1_zero_shot"],  label="R1: Zero-shot (cross-family)"),
        mpatches.Patch(color=REGIME_COLORS["R2_procrustes"], label="R2: Procrustes-aligned"),
        mpatches.Patch(color=REGIME_COLORS["R3_same_base"],  label="R3: Same-base ceiling"),
        mpatches.Patch(color=REGIME_COLORS["ctrl_random"],   label="Control: random direction"),
    ]
    ax.legend(handles=patches, fontsize=8, loc="upper right")

    plt.tight_layout()
    out = os.path.join(fig_dir, "transfer_bar.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")

    # ── Print summary table ───────────────────────────────────────
    print("\n  ┌─────────────────────────────────────────────────────┐")
    print("  │  E4 Transfer Summary                                │")
    print("  ├──────────────────┬──────────┬──────────┬────────────┤")
    print("  │ Regime           │  ΔRR     │  KL      │ Efficiency │")
    print("  ├──────────────────┼──────────┼──────────┼────────────┤")
    for row in valid_rows:
        drr_s = f"{row['delta_rr']:.3f}" if row['delta_rr'] is not None else "  N/A"
        kl_s  = f"{row['kl']:.3f}"       if row['kl']       is not None else "  N/A"
        eff_s = f"{row['transfer_efficiency']:.3f}" if row['transfer_efficiency'] is not None else "  N/A"
        flag  = " ⚠" if row.get("degenerate") else "  "
        label = REGIME_LABELS.get(row["regime"], row["regime"]).replace("\n", " ")
        print(f"  │ {label:<16} │ {drr_s:>8} │ {kl_s:>8}{flag}│ {eff_s:>10} │")
    print("  └──────────────────┴──────────┴──────────┴────────────┘")
