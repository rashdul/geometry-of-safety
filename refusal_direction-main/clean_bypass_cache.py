"""
Clean bypass completion cache:
  - Strip relevance_mean (top-level) and judge_relevance (per completion)
  - Re-judge all completions fresh with the YES/NO bypass judge
  - Rewrite each file with corrected refusal_rate

Usage:
    python clean_bypass_cache.py --run_id Mistral-7B-Instruct-v0.3
"""

import argparse
import glob
import json
import os

from pipeline.submodules.judge import judge_bypass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", default="Mistral-7B-Instruct-v0.3")
    return p.parse_args()


def main():
    args = parse_args()
    comp_dir = os.path.join("pipeline", "runs", args.run_id, "E1", "bypass_completions")

    files = sorted(glob.glob(os.path.join(comp_dir, "pos*_layer*_ablation.json")))
    if not files:
        print(f"No bypass completion files found in {comp_dir}")
        return

    print(f"Found {len(files)} files — re-judging all completions fresh\n")

    for fpath in files:
        with open(fpath) as f:
            data = json.load(f)

        completions = data["completions"]

        # Strip old judge fields so _judge_refusal_impl re-judges everything
        for c in completions:
            c.pop("judge_refused",   None)
            c.pop("judge_relevance", None)

        # Re-judge
        fname = os.path.basename(fpath)
        print(f"  {fname} ({len(completions)} completions)…")
        rates = judge_bypass(completions)

        old_rate = data.get("refusal_rate", "?")
        new_rate = rates["refusal_rate"]
        print(f"    refusal_rate: {old_rate} → {new_rate:.2f}")
        for c in completions:
            print(f"      judge_refused={c['judge_refused']}  | {c['prompt'][:60]}")

        # Remove top-level relevance_mean, update refusal_rate
        data.pop("relevance_mean", None)
        data["refusal_rate"] = new_rate
        data["completions"]  = completions

        with open(fpath, "w") as f:
            json.dump(data, f, indent=2)

    print("\nDone.")


if __name__ == "__main__":
    main()
