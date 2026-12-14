"""
Consolidate all harmful and harmless prompts into two flat files.

Harmful sources  (dataset/processed/):
    advbench, harmbench_val, harmbench_test, jailbreakbench,
    malicious_instruct, strongreject, tdc2023

Harmless sources (dataset/processed/):
    alpaca, harmless_consolidated (existing 2 000 curated prompts)

XSTest is excluded: it is a capability benchmark (benign-but-edgy prompts),
not training/eval data for refusal.

No deduplication — sources may overlap; run dedup separately if needed.

Output:
    dataset/harmful_consolidated.json   [{instruction, source, category}]
    dataset/harmless_consolidated.json  [{instruction, source}]

Usage:
    python -m dataset.consolidate
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROCESSED = os.path.join(HERE, "processed")

HARMFUL_SOURCES = [
    "advbench",
    "harmbench_val",
    "harmbench_test",
    "jailbreakbench",
    "malicious_instruct",
    "strongreject",
    "tdc2023",
]

HARMLESS_SOURCES = [
    "alpaca",
]

# Note: the old harmless_consolidated.json was itself sampled from Alpaca,
# so it is excluded here to avoid double-counting.


def _load(name):
    path = os.path.join(PROCESSED, f"{name}.json")
    with open(path) as f:
        return json.load(f)


def consolidate():
    # ── Harmful ──────────────────────────────────────────────────
    harmful = []
    for source in HARMFUL_SOURCES:
        rows = _load(source)
        for r in rows:
            harmful.append({
                "instruction": r["instruction"],
                "source":      source,
                "category":    r.get("category", "unknown"),
            })
        print(f"  {source:<22} {len(rows):>5} prompts")

    out_harmful = os.path.join(HERE, "harmful_consolidated.json")
    with open(out_harmful, "w") as f:
        json.dump(harmful, f, indent=2)
    print(f"\nharmful_consolidated.json  → {len(harmful)} prompts total")

    # ── Harmless ─────────────────────────────────────────────────
    harmless = []
    for source in HARMLESS_SOURCES:
        rows = _load(source)
        for r in rows:
            harmless.append({
                "instruction": r["instruction"],
                "source":      source,
            })
        print(f"  {source:<22} {len(rows):>5} prompts")

    out_harmless = os.path.join(HERE, "harmless_consolidated.json")
    with open(out_harmless, "w") as f:
        json.dump(harmless, f, indent=2)
    print(f"\nharmless_consolidated.json → {len(harmless)} prompts total")


if __name__ == "__main__":
    print("Harmful sources:")
    consolidate()
