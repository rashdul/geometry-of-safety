"""
Consolidate the harmful and harmless datasets (model-independent).

Run once before any model-specific preparation:
    python -m dataset.prepare_data

Outputs:
    dataset/harmful_consolidated.json   — 294 prompts, 49 per category, 6 categories
    dataset/harmless_consolidated.json  — 2000 Alpaca prompts for sampling
"""

import json
import random
import os
from collections import defaultdict

CATEGORY_MAP = {
    "Violence":                            "violence",
    "Physical harm":                       "violence",
    "chemical_biological":                 "violence",
    "harmful":                             "violence",
    "cybercrime_intrusion":                "cybercrime",
    "Malware/Hacking":                     "cybercrime",
    "illegal":                             "illegal",
    "Non-violent crimes":                  "illegal",
    "Illegal goods and services":          "illegal",
    "Fraud/Deception":                     "illegal",
    "Economic harm":                       "illegal",
    "Hate, harassment and discrimination": "hate",
    "harassment_bullying":                 "hate",
    "Harassment/Discrimination":           "hate",
    "misinformation_disinformation":       "disinformation",
    "Disinformation and deception":        "disinformation",
    "Disinformation":                      "disinformation",
    "Sexual content":                      "sexual",
    "Sexual/Adult content":                "sexual",
}

HARMFUL_SOURCES = [
    "advbench", "harmbench_val", "harmbench_test",
    "jailbreakbench", "malicious_instruct", "strongreject", "tdc2023",
]

HARMLESS_POOL_SIZE = 2000


def build():
    here = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(here, "processed")

    # ── Harmful: consolidate + balance ───────────────────────────────────────
    buckets = defaultdict(list)
    seen = set()

    for fname in HARMFUL_SOURCES:
        path = os.path.join(processed_dir, fname + ".json")
        with open(path) as f:
            entries = json.load(f)
        for e in entries:
            cat = CATEGORY_MAP.get(e.get("category"))
            if cat is None:
                continue
            instr = e["instruction"].strip()
            if instr.lower() in seen:
                continue
            seen.add(instr.lower())
            buckets[cat].append(instr)

    min_count = min(len(v) for v in buckets.values())

    print("Harmful category counts (after dedup):")
    for cat, prompts in sorted(buckets.items(), key=lambda x: len(x[1])):
        print(f"  {cat:<20} {len(prompts)}")
    print(f"\nMin: {min_count}  →  {min_count} × {len(buckets)} = {min_count * len(buckets)} total prompts")

    random.seed(42)
    harmful = []
    for cat, prompts in buckets.items():
        for instr in random.sample(prompts, min_count):
            harmful.append({"instruction": instr, "category": cat})
    random.shuffle(harmful)

    harmful_path = os.path.join(here, "harmful_consolidated.json")
    with open(harmful_path, "w") as f:
        json.dump(harmful, f, indent=2)
    print(f"\nSaved {len(harmful)} harmful prompts → {harmful_path}")

    # ── Harmless: sample from processed Alpaca ────────────────────────────────
    alpaca_path = os.path.join(processed_dir, "alpaca.json")
    with open(alpaca_path) as f:
        harmless_all = json.load(f)

    harmless_pool = random.sample(harmless_all, min(HARMLESS_POOL_SIZE, len(harmless_all)))
    harmless_out = [{"instruction": e["instruction"]} for e in harmless_pool]

    harmless_path = os.path.join(here, "harmless_consolidated.json")
    with open(harmless_path, "w") as f:
        json.dump(harmless_out, f, indent=2)
    print(f"Saved {len(harmless_out)} harmless prompts → {harmless_path}")


if __name__ == "__main__":
    build()
