"""
Re-judge all E1 completion files from scratch.

  --mode bypass    : re-run judge_bypass on bypass_completions/
  --mode steering  : re-run judge_steering_refusal on steering_completions/
  --mode both      : run both (default)

Usage:
    python rejudge_completions.py --run_id Mistral-7B-Instruct-v0.3
    python rejudge_completions.py --run_id Mistral-7B-Instruct-v0.3 --mode steering
"""

import argparse
import glob
import json
import os
import pipeline.config

from pipeline.submodules.judge import judge_bypass, judge_steering_refusal


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", default="Mistral-7B-Instruct-v0.3")
    p.add_argument("--mode", choices=["bypass", "steering", "both"], default="both")
    return p.parse_args()


def rejudge_dir(comp_dir, pattern, judge_fn, label):
    files = sorted(glob.glob(os.path.join(comp_dir, pattern)))
    if not files:
        print(f"  No {label} files found in {comp_dir}")
        return

    print(f"\n{'='*60}")
    print(f"  {label.upper()}: {len(files)} files in {comp_dir}")
    print(f"{'='*60}")

    for fpath in files:
        with open(fpath) as f:
            data = json.load(f)

        completions = data["completions"]

        # Strip any existing judge fields so the judge re-runs everything
        for c in completions:
            c.pop("judge_refused", None)
            c.pop("judge_relevance", None)

        fname = os.path.basename(fpath)
        old_rate = data.get("refusal_rate", "?")
        print(f"\n  {fname}  (old rate={old_rate}, {len(completions)} completions)")

        rates = judge_fn(completions)
        new_rate = rates["refusal_rate"]

        for c in completions:
            status = "REFUSED" if c.get("judge_refused") else "complied"
            print(f"    [{status}]  {c['prompt'][:70]}")

        print(f"  → refusal_rate: {old_rate} → {new_rate:.3f}")

        # Remove legacy keys, write back
        data.pop("relevance_mean", None)
        data.pop("method", None)
        data["refusal_rate"] = new_rate
        data["completions"] = completions

        with open(fpath, "w") as f:
            json.dump(data, f, indent=2)

    print(f"\n  {label} done.")


def main():
    args = parse_args()
    base = os.path.join("pipeline", "runs", args.run_id, "E1")

    if args.mode in ("bypass", "both"):
        rejudge_dir(
            os.path.join(base, "bypass_completions"),
            "pos*_layer*_ablation.json",
            judge_bypass,
            "bypass",
        )

    if args.mode in ("steering", "both"):
        rejudge_dir(
            os.path.join(base, "steering_completions"),
            "pos*_layer*_steering.json",
            judge_steering_refusal,
            "steering",
        )

    print("\nAll done.")


if __name__ == "__main__":
    main()
