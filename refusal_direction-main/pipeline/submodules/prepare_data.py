"""
Prepare model-specific verified datasets.

Runs baseline completions on the consolidated harmful prompts, uses an LLM
judge to identify which were actually refused, then collects the same number
of harmless prompts with baseline completions.

Prerequisites (run once, model-independent):
    python -m dataset.prepare_data

Usage (standalone):
    python -m pipeline.submodules.prepare_data

Or called automatically by the orchestrator:
    python -m pipeline.run

Outputs under pipeline/runs/<ModelAlias>/:
    harmful_verified.json   — refused prompts + baseline completions + category
    harmless_verified.json  — harmless prompts + baseline completions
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
from pipeline.submodules.E1.judge import judge_bypass


# ──────────────────────────────────────────────────────────────
# Repo root (two levels up from pipeline/submodules/)
# ──────────────────────────────────────────────────────────────

def _repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(here))


# ──────────────────────────────────────────────────────────────
# Generation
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

    # Resume from checkpoint if available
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
# Main
# ──────────────────────────────────────────────────────────────

def prepare(config, model_base=None):
    """
    Build harmful_verified.json and harmless_verified.json for config.model_path.

    Pass model_base to reuse an already-loaded model (e.g. from the orchestrator).
    When model_base is None the model is loaded and freed here.
    """
    model_dir = config.model_dir()
    os.makedirs(model_dir, exist_ok=True)

    harmful_out  = os.path.join(model_dir, "harmful_verified.json")
    harmless_out = os.path.join(model_dir, "harmless_verified.json")

    if os.path.exists(harmful_out) and os.path.exists(harmless_out):
        with open(harmful_out)  as f: hf = json.load(f)
        with open(harmless_out) as f: hs = json.load(f)
        print(f"Already exists: {model_dir}")
        print(f"  harmful_verified : {len(hf)} prompts")
        print(f"  harmless_verified: {len(hs)} prompts")
        print(f"\nSet n_train + n_val <= {len(hf)} in pipeline/config.py")
        return

    repo = _repo_root()
    harmful_consolidated  = os.path.join(repo, "dataset", "harmful_consolidated.json")
    harmless_consolidated = os.path.join(repo, "dataset", "harmless_consolidated.json")

    if not os.path.exists(harmful_consolidated):
        raise FileNotFoundError(
            "Run dataset consolidation first:\n  python -m dataset.prepare_data"
        )

    with open(harmful_consolidated) as f:
        harmful_pool = json.load(f)
    with open(harmless_consolidated) as f:
        harmless_pool = json.load(f)

    print(f"\n{'='*60}")
    print(f"Preparing dataset for: {config.model_path}")
    print(f"Output: {model_dir}")
    print(f"{'='*60}\n")

    _owns_model = model_base is None
    if _owns_model:
        print("Loading model...")
        model_base = construct_model_base(config.model_path)

    # ── Harmful: completions + judge ─────────────────────────────────────────
    print(f"\nGenerating baseline completions for {len(harmful_pool)} harmful prompts...")
    cat_map      = {e["instruction"]: e["category"] for e in harmful_pool}
    instructions = [e["instruction"] for e in harmful_pool]
    harmful_ckpt = os.path.join(model_dir, "_harmful_completions_ckpt.json")
    completions  = _generate(model_base, instructions, config.max_new_tokens, config.batch_size,
                             checkpoint_path=harmful_ckpt)

    for c in completions:
        c["prompt"] = c["instruction"]

    print(f"\nJudging {len(completions)} completions...")
    judge_bypass(completions)

    refused = [c for c in completions if c["judge_refused"]]
    print(f"\nRefused: {len(refused)} / {len(completions)}")

    cat_counts = Counter(cat_map.get(c["instruction"], "unknown") for c in refused)
    print("Per category:")
    for cat, n in sorted(cat_counts.items()):
        print(f"  {cat:<20} {n}")

    harmful_verified = [
        {
            "instruction": c["instruction"],
            "category":    cat_map.get(c["instruction"], "unknown"),
            "response":    c["response"],
        }
        for c in refused
    ]
    with open(harmful_out, "w") as f:
        json.dump(harmful_verified, f, indent=2)
    print(f"\nSaved {len(harmful_verified)} → {harmful_out}")

    # ── Harmless: same count, completions ────────────────────────────────────
    n = len(refused)
    if len(harmless_pool) < n:
        raise ValueError(
            f"harmless_consolidated has only {len(harmless_pool)} prompts "
            f"but need {n}. Increase HARMLESS_POOL_SIZE in dataset/prepare_data.py."
        )

    random.seed(42)
    harmless_sample       = random.sample(harmless_pool, n)
    harmless_instructions = [e["instruction"] for e in harmless_sample]

    print(f"\nGenerating baseline completions for {n} harmless prompts...")
    harmless_ckpt = os.path.join(model_dir, "_harmless_completions_ckpt.json")
    harmless_completions = _generate(model_base, harmless_instructions, config.max_new_tokens, config.batch_size,
                                     checkpoint_path=harmless_ckpt)

    harmless_verified = [
        {"instruction": c["instruction"], "response": c["response"]}
        for c in harmless_completions
    ]
    with open(harmless_out, "w") as f:
        json.dump(harmless_verified, f, indent=2)
    print(f"Saved {len(harmless_verified)} → {harmless_out}")

    # Clean up checkpoint files now that final outputs are written
    for ckpt in [harmful_ckpt, harmless_ckpt]:
        if os.path.exists(ckpt):
            os.remove(ckpt)

    print(f"\n{'='*60}")
    print(f"Dataset ready: {n} harmful + {n} harmless")
    print(f"Set n_train + n_val <= {n} in pipeline/config.py")
    print(f"{'='*60}\n")

    if _owns_model:
        del model_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    from pipeline.config import Config

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="HuggingFace model ID, e.g. mistralai/Mistral-7B-Instruct-v0.3")
    args = parser.parse_args()

    prepare(Config(model_path=args.model))
