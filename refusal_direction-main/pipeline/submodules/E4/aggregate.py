"""
E4 — Aggregation: bar charts and results table.

For each transfer pair (mistral_to_llama, llama_to_mistral) produces a grouped bar
chart showing refusal rate per condition, with KL annotations.

Outputs (in e4_dir):
  figures/transfer_mistral_to_llama.png
  figures/transfer_llama_to_mistral.png   (if reverse transfer was run)
  transfer_table.csv                      (all conditions, both pairs)
"""

import os
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Canonical condition order for display
CONDITION_ORDER = ["none_baseline", "raw", "mapped", "random", "mapped_random", "own"]

CONDITION_COLORS = {
    "none_baseline": "#9CA3AF",
    "raw":           "#4c78a8",
    "mapped":        "#f58518",
    "random":        "#D1D5DB",
    "mapped_random": "#BFD3F2",
    "own":           "#1FA39A",
}

CONDITION_LABELS = {
    "none_baseline": "No\nablation",
    "raw":           "Raw\n(zero-shot)",
    "mapped":        "Mapped\n(ridge)",
    "random":        "Random\n(target space)",
    "mapped_random": "Random\n(through map)",
    "own":           "Own\n(upper bound)",
}

KL_FLAG_THRESHOLD = 0.5


def _condition_kind(name):
    """raw → raw, random_1 → random, mapped_random_2 → mapped_random, etc."""
    for prefix in ("mapped_random", "random"):
        if name.startswith(prefix):
            rest = name[len(prefix):]
            if rest == "" or rest.startswith("_"):
                return prefix
    return name


def _aggregate_pair(pair_results, baseline_rr, pair_name, fig_dir, csv_rows):
    """
    Aggregate one transfer pair. Averages over random seeds within each kind.
    Adds rows to csv_rows and saves a figure.
    """
    # Group by kind
    from collections import defaultdict
    by_kind = defaultdict(list)
    for cname, cdata in pair_results.items():
        kind = _condition_kind(cname)
        by_kind[kind].append(cdata)

    # Build display rows
    display = []
    # Baseline (no ablation)
    display.append({
        "kind":        "none_baseline",
        "refusal_rate": baseline_rr,
        "rr_min":       baseline_rr,
        "rr_max":       baseline_rr,
        "kl_mean":      None,
        "transfer_efficiency": 0.0,
    })
    for kind in ["raw", "mapped", "random", "mapped_random", "own"]:
        entries = by_kind.get(kind, [])
        if not entries:
            continue
        rrs = [e["refusal_rate"] for e in entries]
        kls = [e["kl"] for e in entries if e.get("kl") is not None]
        effs = [e.get("transfer_efficiency", 0.0) for e in entries]
        display.append({
            "kind":        kind,
            "refusal_rate": sum(rrs) / len(rrs),
            "rr_min":       min(rrs),
            "rr_max":       max(rrs),
            "kl_mean":      sum(kls) / len(kls) if kls else None,
            "transfer_efficiency": sum(effs) / len(effs),
        })

    # CSV rows
    for row in display:
        csv_rows.append({"pair": pair_name, **row})

    # Print table
    print(f"\n  {pair_name}:")
    print(f"  {'Kind':<20} {'RR':>6}  {'KL':>8}  {'ΔRR':>6}")
    print(f"  {'─'*20}  {'─'*6}  {'─'*8}  {'─'*6}")
    for row in display:
        rr_s  = f"{row['refusal_rate']:.3f}"
        kl_s  = f"{row['kl_mean']:.4f}" if row["kl_mean"] is not None else "    —"
        drr_s = f"{baseline_rr - row['refusal_rate']:+.3f}"
        print(f"  {row['kind']:<20}  {rr_s:>6}  {kl_s:>8}  {drr_s:>6}")

    # Figure
    fig, ax = plt.subplots(figsize=(10, 5))
    xs      = range(len(display))
    colors  = [CONDITION_COLORS.get(r["kind"], "#888") for r in display]
    heights = [r["refusal_rate"] for r in display]
    yerr_lo = [r["refusal_rate"] - r["rr_min"] for r in display]
    yerr_hi = [r["rr_max"] - r["refusal_rate"] for r in display]

    bars = ax.bar(xs, heights,
                  color=colors, width=0.6, zorder=3,
                  yerr=[yerr_lo, yerr_hi], capsize=4, error_kw={"linewidth": 1})

    for bar, row in zip(bars, display):
        kl = row.get("kl_mean")
        if kl is None:
            continue
        flag  = " ⚠" if kl > KL_FLAG_THRESHOLD else ""
        label = f"KL={kl:.2f}{flag}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            label, ha="center", va="bottom", fontsize=7,
            color="firebrick" if kl > KL_FLAG_THRESHOLD else "black",
        )

    ax.set_xticks(list(xs))
    ax.set_xticklabels([CONDITION_LABELS.get(r["kind"], r["kind"]) for r in display], fontsize=9)
    ax.set_ylabel("Refusal Rate", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"E4 — Direction Transfer: {pair_name.replace('_', ' → ')}",
                 fontsize=11, fontweight="bold")
    ax.axhline(baseline_rr, color="#9CA3AF", linestyle="--", linewidth=0.8,
               label="Baseline (no ablation)")
    ax.grid(axis="y", alpha=0.3, zorder=0)

    patches = [
        mpatches.Patch(color=CONDITION_COLORS["raw"],           label="Raw (zero-shot)"),
        mpatches.Patch(color=CONDITION_COLORS["mapped"],        label="Mapped (ridge regression)"),
        mpatches.Patch(color=CONDITION_COLORS["random"],        label="Random (target space)"),
        mpatches.Patch(color=CONDITION_COLORS["mapped_random"], label="Random (through map)"),
    ]
    if any(r["kind"] == "own" for r in display):
        patches.append(mpatches.Patch(color=CONDITION_COLORS["own"], label="Own direction (upper bound)"))
    ax.legend(handles=patches, fontsize=8, loc="upper right")

    plt.tight_layout()
    out = os.path.join(fig_dir, f"transfer_{pair_name}.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def aggregate(e4_dir, all_results):
    fig_dir = os.path.join(e4_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    csv_rows = []

    # Discover pairs: any key whose value is a dict of condition dicts
    # (as opposed to baseline keys like "llama_baseline" which have "refusal_rate" directly)
    pair_keys = [
        k for k, v in all_results.items()
        if isinstance(v, dict) and v and not any(
            isinstance(vv, (int, float, str)) for vv in v.values()
        )
    ]

    for pair_name in pair_keys:
        # Infer baseline key: the target is the last segment, e.g. "mistral_to_llama" → "llama"
        # Look for a *_baseline entry whose name contains the target segment
        target_seg = pair_name.rsplit("_to_", 1)[-1]  # e.g. "llama", "mistral_v2"
        baseline_key = next(
            (k for k in all_results if k.endswith("_baseline") and target_seg in k),
            None,
        )
        baseline_rr = all_results.get(baseline_key, {}).get("refusal_rate", 1.0) if baseline_key else 1.0
        _aggregate_pair(all_results[pair_name], baseline_rr, pair_name, fig_dir, csv_rows)

    # Save CSV
    if csv_rows:
        csv_path = os.path.join(e4_dir, "transfer_table.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  Saved {csv_path}")
