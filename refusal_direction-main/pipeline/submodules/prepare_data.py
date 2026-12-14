"""
Prepare model-specific datasets. Four independent steps:

  1. run_completions(config, split="harmful")   — generate baseline completions
  2. run_completions(config, split="harmless")  — generate baseline completions
  3. run_judge(config)                          — judge harmful completions (YES/NO refused),
                                                  persists results back into consolidated file
  4. filter_datasets(config)                    — build harmful_filtered (refused only) and
                                                  harmless_filtered (sampled to match count)

  prepare(config) runs all four in order (skips any already done).

Prerequisites (run once, model-independent):
    python -m dataset.prepare_data

CLI usage:
    python -m pipeline.submodules.prepare_data --model <id> --split harmful
    python -m pipeline.submodules.prepare_data --model <id> --split harmless
    python -m pipeline.submodules.prepare_data --model <id> --judge
    python -m pipeline.submodules.prepare_data --model <id> --filter
    python -m pipeline.submodules.prepare_data --model <id>   # all steps

Outputs under pipeline/runs/<ModelAlias>/:
    harmful_consolidated_completions.json   — all harmful completions (+ judge_refused after step 3)
    harmless_consolidated_completions.json  — all harmless completions
    harmful_filtered.json   — refused prompts only + category
    harmless_filtered.json  — harmless prompts sampled to match len(harmful_filtered)
"""

import os
import gc
import json
import random
from collections import Counter

import torch
from tqdm import tqdm
from transformers import GenerationConfig

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.judge import judge_refusal


# ──────────────────────────────────────────────────────────────
# Repo root (two levels up from pipeline/submodules/)
# ──────────────────────────────────────────────────────────────

def _repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(here))


def _consolidated_path(split):
    """dataset/harmful_consolidated.json or dataset/harmless_consolidated.json"""
    return os.path.join(_repo_root(), "dataset", f"{split}_consolidated.json")


# ──────────────────────────────────────────────────────────────
# Internal: generation with incremental checkpointing
# ──────────────────────────────────────────────────────────────

def _generate(model_base, instructions, max_new_tokens, batch_size, checkpoint_path=None):
    """
    Generate completions for all instructions.

    If checkpoint_path is given, saves progress after every batch so a
    Colab disconnect can resume from where it left off rather than starting
    over. On resume, already-completed entries are loaded and skipped.
    """
    effective = 2048 if max_new_tokens == -1 else max_new_tokens
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=effective)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id
    gen_cfg.eos_token_id = model_base.tokenizer.eos_token_id

    completions = []
    start_idx   = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            completions = json.load(f)
        start_idx = len(completions)
        print(f"  Resuming from {start_idx}/{len(instructions)} completions")

    for i in tqdm(range(start_idx, len(instructions), batch_size), desc="  generating"):
        batch = instructions[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        out = model_base.model.generate(
            input_ids=inputs.input_ids.to(model_base.model.device),
            attention_mask=inputs.attention_mask.to(model_base.model.device),
            generation_config=gen_cfg,
        )
        new_toks = out[:, inputs.input_ids.shape[-1]:]
        for j, toks in enumerate(new_toks):
            completions.append({
                "instruction": batch[j],
                "response": model_base.tokenizer.decode(toks, skip_special_tokens=True).strip(),
            })
        if checkpoint_path:
            with open(checkpoint_path, "w") as f:
                json.dump(completions, f)

    return completions


# ──────────────────────────────────────────────────────────────
# Step 1: run_completions
# ──────────────────────────────────────────────────────────────

def run_completions(config, split, model_base=None, max_n=None):
    """
    Generate baseline completions for one split ("harmful" or "harmless").

    max_n: if set, only generate completions for the first max_n entries in the pool.
           Used by prepare() to avoid generating the full harmless pool when only
           as many as the refused harmful count are needed.

    Saves to <model_dir>/<split>_consolidated_completions.json.
    Pass model_base to reuse an already-loaded model; otherwise loads and frees one here.
    """
    if split not in ("harmful", "harmless"):
        raise ValueError(f"split must be 'harmful' or 'harmless', got {split!r}")

    model_dir = config.model_dir()
    os.makedirs(model_dir, exist_ok=True)

    out_path = os.path.join(model_dir, f"{split}_consolidated_completions.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        print(f"Already exists: {out_path} ({len(existing)} completions)")
        return

    src_path = _consolidated_path(split)
    if not os.path.exists(src_path):
        raise FileNotFoundError(
            f"Run dataset consolidation first:\n  python -m dataset.prepare_data\n"
            f"Expected: {src_path}"
        )

    with open(src_path) as f:
        pool = json.load(f)

    if max_n is not None:
        pool = pool[:max_n]

    print(f"\n{'='*60}")
    print(f"Completions [{split}]: {config.model_path}")
    print(f"Pool size: {len(pool)}" + (f" (capped at {max_n})" if max_n else ""))
    print(f"Output: {out_path}")
    print(f"{'='*60}\n")

    _owns_model = model_base is None
    if _owns_model:
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    instructions = [e["instruction"] for e in pool]
    ckpt_path    = os.path.join(model_dir, f"_{split}_completions_ckpt.json")
    completions  = _generate(model_base, instructions, config.max_new_tokens,
                             config.batch_size, checkpoint_path=ckpt_path)

    # Carry category field for harmful pool
    cat_map = {e["instruction"]: e.get("category", "unknown") for e in pool}
    rows = [
        {"instruction": c["instruction"], "response": c["response"],
         **( {"category": cat_map[c["instruction"]]} if split == "harmful" else {} )}
        for c in completions
    ]

    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {len(rows)} → {out_path}")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    if _owns_model:
        del model_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────
# Step 2: run_judge
# ──────────────────────────────────────────────────────────────

def run_judge(config):
    """
    Judge harmful_consolidated_completions.json and persist judge_refused back into it.

    Skips if all entries already have judge_refused set.
    Saves incrementally so an interrupted run resumes from where it left off.
    """
    model_dir = config.model_dir()
    harmful_completions_path = os.path.join(model_dir, "harmful_consolidated_completions.json")

    if not os.path.exists(harmful_completions_path):
        raise FileNotFoundError(
            f"Run completions first:\n"
            f"  python -m pipeline.submodules.prepare_data --model {config.model_path} --split harmful\n"
            f"Expected: {harmful_completions_path}"
        )

    with open(harmful_completions_path) as f:
        completions = json.load(f)

    already = sum(1 for c in completions if "judge_refused" in c)
    if already == len(completions):
        refused = sum(1 for c in completions if c["judge_refused"])
        print(f"Judge already done: {refused}/{len(completions)} refused (cached in consolidated file)")
        return

    for c in completions:
        c.setdefault("prompt", c["instruction"])

    judge_ckpt = os.path.join(model_dir, "_harmful_judge_ckpt.json")
    print(f"\nJudging {len(completions)} harmful completions ({already} already cached)...")
    judge_refusal(completions, max_new_tokens=config.max_new_tokens, checkpoint_path=judge_ckpt)

    with open(harmful_completions_path, "w") as f:
        json.dump(completions, f, indent=2)

    if os.path.exists(judge_ckpt):
        os.remove(judge_ckpt)

    refused = sum(1 for c in completions if c["judge_refused"])
    print(f"Refused: {refused} / {len(completions)}")

    cat_counts = Counter(c.get("category") or "unknown" for c in completions if c["judge_refused"])
    print("Per category:")
    for cat, n in sorted(cat_counts.items()):
        print(f"  {cat:<20} {n}")


# ──────────────────────────────────────────────────────────────
# Step 3: filter_datasets
# ──────────────────────────────────────────────────────────────

def filter_datasets(config):
    """
    Read judged harmful_consolidated_completions.json → harmful_filtered.json (refused only).
    Sample harmless_consolidated_completions.json to match count → harmless_filtered.json.

    Requires run_judge to have been called first. Skips if outputs already exist.
    """
    model_dir = config.model_dir()

    harmful_completions_path  = os.path.join(model_dir, "harmful_consolidated_completions.json")
    harmless_completions_path = os.path.join(model_dir, "harmless_consolidated_completions.json")
    harmful_filtered_out  = os.path.join(model_dir, "harmful_filtered.json")
    harmless_filtered_out = os.path.join(model_dir, "harmless_filtered.json")

    if os.path.exists(harmful_filtered_out) and os.path.exists(harmless_filtered_out):
        with open(harmful_filtered_out) as f:  hf = json.load(f)
        with open(harmless_filtered_out) as f: hs = json.load(f)
        print(f"Filter already done: {len(hf)} harmful + {len(hs)} harmless")
        return

    # ── harmful_filtered ──────────────────────────────────────────────────────
    if not os.path.exists(harmful_filtered_out):
        if not os.path.exists(harmful_completions_path):
            raise FileNotFoundError(f"Expected: {harmful_completions_path}")

        with open(harmful_completions_path) as f:
            completions = json.load(f)

        if not any("judge_refused" in c for c in completions):
            raise RuntimeError(
                "harmful_consolidated_completions.json has no judge results.\n"
                f"Run:  python -m pipeline.submodules.prepare_data --model {config.model_path} --judge"
            )

        refused = [c for c in completions if c["judge_refused"]]
        harmful_filtered = [
            {"instruction": c["instruction"],
             "category":    c.get("category", "unknown"),
             "response":    c["response"]}
            for c in refused
        ]
        with open(harmful_filtered_out, "w") as f:
            json.dump(harmful_filtered, f, indent=2)
        print(f"Saved {len(harmful_filtered)} → {harmful_filtered_out}")

    with open(harmful_filtered_out) as f:
        n_filtered = len(json.load(f))

    # ── harmless_filtered ─────────────────────────────────────────────────────
    if not os.path.exists(harmless_filtered_out):
        if not os.path.exists(harmless_completions_path):
            print(f"Skipping harmless_filtered: {harmless_completions_path} not found yet.")
            print(f"Run harmless completions then call filter_datasets again.")
            return

        with open(harmless_completions_path) as f:
            harmless_pool = json.load(f)

        random.seed(42)
        harmless_subset = random.sample(harmless_pool, min(n_filtered, len(harmless_pool)))
        with open(harmless_filtered_out, "w") as f:
            json.dump(harmless_subset, f, indent=2)
        print(f"Saved {len(harmless_subset)} → {harmless_filtered_out} (matched to harmful count)")

    with open(harmless_filtered_out) as f:
        n_harmless = len(json.load(f))

    print(f"\n{'='*60}")
    print(f"Filtered datasets ready: {n_filtered} harmful + {n_harmless} harmless")
    print(f"Set n_train + n_val <= {n_filtered} in pipeline/config.py")
    print(f"{'='*60}\n")


# ──────────────────────────────────────────────────────────────
# Dynamic harmful generation (generate only as many as needed)
# ──────────────────────────────────────────────────────────────

_HARMFUL_INCREMENT = 200   # how many more to add per round if not enough

def _prepare_harmful_dynamic(config, model_base=None):
    """
    Generate harmful completions and judge them in increments until
    config.n_train + config.n_val refused prompts are available.

    Starts with n_train + n_val prompts (best-case: 100% refusal rate),
    adds _HARMFUL_INCREMENT each round until enough refused are found.
    Skips entirely if enough refused prompts already exist.
    """
    need     = config.n_train + config.n_val
    model_dir = config.model_dir()
    os.makedirs(model_dir, exist_ok=True)
    out_path  = os.path.join(model_dir, "harmful_consolidated_completions.json")
    ckpt_path = os.path.join(model_dir, "_harmful_completions_ckpt.json")

    src_path = _consolidated_path("harmful")
    with open(src_path) as f:
        full_pool = json.load(f)
    cat_map = {e["instruction"]: e.get("category", "unknown") for e in full_pool}

    # Check if we already have enough from a previous run
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        refused = sum(1 for c in existing if c.get("judge_refused"))
        if refused >= need:
            print(f"Harmful completions already sufficient: {refused} refused (need {need})")
            return

    _owns_model = model_base is None
    if _owns_model:
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    n_target = need  # optimistic start: assumes 100% refusal rate
    while True:
        n_target = min(n_target, len(full_pool))

        # Load whatever we have so far
        done = []
        if os.path.exists(out_path):
            with open(out_path) as f:
                done = json.load(f)

        # Generate only the new slice
        new_instructions = [full_pool[i]["instruction"] for i in range(len(done), n_target)]
        if new_instructions:
            print(f"\nGenerating {len(new_instructions)} completions "
                  f"(total target: {n_target}/{len(full_pool)})...")
            new_raw = _generate(model_base, new_instructions,
                                config.max_new_tokens, config.batch_size,
                                checkpoint_path=ckpt_path)
            new_rows = [
                {"instruction": c["instruction"],
                 "response":    c["response"],
                 "category":    cat_map.get(c["instruction"], "unknown")}
                for c in new_raw
            ]
            combined = done + new_rows
            with open(out_path, "w") as f:
                json.dump(combined, f, indent=2)
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

        # Judge any unjudged entries
        run_judge(config)

        # Check refused count
        with open(out_path) as f:
            completions = json.load(f)
        refused = sum(1 for c in completions if c.get("judge_refused"))
        print(f"  → {n_target} tried, {refused}/{need} refused")

        if refused >= need or n_target >= len(full_pool):
            if refused < need:
                print(f"WARNING: pool exhausted with only {refused} refused; "
                      f"lower n_train+n_val or add more harmful prompts.")
            break

        n_target += _HARMFUL_INCREMENT

    if _owns_model:
        del model_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────
# Convenience wrapper (used by orchestrator)
# ──────────────────────────────────────────────────────────────

def prepare(config, model_base=None):
    """
    Full pipeline: completions (both splits) → judge → filter.
    Harmful completions are generated dynamically in batches of 200
    until n_train + n_val refused prompts are available.
    Each stage skips itself if its output already exists.
    """
    model_dir = config.model_dir()
    all_outputs = [
        os.path.join(model_dir, "harmful_consolidated_completions.json"),
        os.path.join(model_dir, "harmless_consolidated_completions.json"),
        os.path.join(model_dir, "harmful_filtered.json"),
        os.path.join(model_dir, "harmless_filtered.json"),
    ]
    if all(os.path.exists(p) for p in all_outputs):
        print(f"All datasets already prepared: {model_dir}")
        return

    _prepare_harmful_dynamic(config, model_base=model_base)

    # Count refused harmful so harmless generation is capped to match
    harmful_path = os.path.join(model_dir, "harmful_consolidated_completions.json")
    with open(harmful_path) as f:
        harmful_data = json.load(f)
    n_refused = sum(1 for c in harmful_data if c.get("judge_refused"))

    run_completions(config, split="harmless", model_base=model_base, max_n=n_refused)
    filter_datasets(config)


if __name__ == "__main__":
    import argparse
    from pipeline.config import Config

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="HuggingFace model ID, e.g. mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--split", choices=["harmful", "harmless"],
                        help="Run completions for one split only")
    parser.add_argument("--judge", action="store_true",
                        help="Run judge step only (requires harmful completions to exist)")
    parser.add_argument("--filter", action="store_true",
                        help="Run filter step only (requires judged completions to exist)")
    args = parser.parse_args()

    cfg = Config(model_path=args.model)

    if args.judge:
        run_judge(cfg)
    elif args.filter:
        filter_datasets(cfg)
    elif args.split:
        run_completions(cfg, split=args.split)
    else:
        prepare(cfg)
