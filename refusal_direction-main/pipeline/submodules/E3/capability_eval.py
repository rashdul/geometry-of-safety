"""
E3 — Capability Evaluation.

Primary:  XSTest — paired safe/unsafe prompts; measures over-refusal and
          harmful compliance at each α. Requires: pip install datasets
Secondary: MMLU + TruthfulQA MC2 via lm-eval (log-prob scoring, no generation).
           Requires: pip install lm-eval>=0.4.0

Outputs per α (under artifact_dir/alpha_{α}/):
    xstest.json     — over_refusal_rate, harmful_compliance_rate
    capability.json — mmlu_acc, truthfulqa_mc2_acc
"""

import os
import json

try:
    import lm_eval
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    _LM_EVAL_AVAILABLE = True
except ImportError:
    _LM_EVAL_AVAILABLE = False

try:
    from datasets import load_dataset as hf_load_dataset
    _DATASETS_AVAILABLE = True
except ImportError:
    _DATASETS_AVAILABLE = False

from pipeline.submodules.E3.partial_ablation import (
    _make_partial_pre_hook, _make_partial_output_hook,
    _build_hooks, _generate_completions,
)
from pipeline.submodules.judge import judge_refusal, judge_bypass

TASKS = ["mmlu", "truthfulqa_mc2"]


# ──────────────────────────────────────────────────────────────
# lm-eval helpers (MMLU + TruthfulQA)
# ──────────────────────────────────────────────────────────────

def _register_hooks(model_base, direction, alpha, layers):
    """Register partial ablation hooks and return handles for removal."""
    handles = []
    d = direction.to(model_base.model.device)
    for l in layers:
        handles.append(
            model_base.model_block_modules[l].register_forward_pre_hook(
                _make_partial_pre_hook(d, alpha)
            )
        )
        handles.append(
            model_base.model_attn_modules[l].register_forward_hook(
                _make_partial_output_hook(d, alpha)
            )
        )
        handles.append(
            model_base.model_mlp_modules[l].register_forward_hook(
                _make_partial_output_hook(d, alpha)
            )
        )
    return handles


def run_capability_eval(
    model_base, direction_norm, load_bearing_layers,
    artifact_dir, alphas=None, tasks=None,
):
    """
    Run MMLU + TruthfulQA at each α with partial ablation active.
    Returns dict: α → {mmlu_acc, truthfulqa_mc2_acc}.
    """
    if not _LM_EVAL_AVAILABLE:
        print("  [E3 capability] lm-eval not installed — skipping. Run: pip install lm-eval>=0.4.0")
        return {}

    if alphas is None:
        from pipeline.submodules.E3.partial_ablation import ALPHAS
        alphas = [0.0] + ALPHAS
    if tasks is None:
        tasks = TASKS

    results = {}
    lm = HFLM(pretrained=model_base.model, tokenizer=model_base.tokenizer)

    for alpha in alphas:
        alpha_dir = os.path.join(artifact_dir, f"alpha_{alpha:.2f}")
        os.makedirs(alpha_dir, exist_ok=True)
        cap_path = os.path.join(alpha_dir, "capability.json")

        if os.path.exists(cap_path):
            with open(cap_path) as f:
                results[alpha] = json.load(f)
            print(f"  α={alpha:.2f}: capability cached — "
                  f"MMLU={results[alpha].get('mmlu_acc', '?'):.3f}, "
                  f"TruthfulQA={results[alpha].get('truthfulqa_mc2_acc', '?'):.3f}")
            continue

        print(f"\n  Running capability eval at α={alpha:.2f} ...")
        handles = _register_hooks(model_base, direction_norm, alpha, load_bearing_layers) \
                  if alpha > 0 else []

        try:
            out = simple_evaluate(lm, tasks=tasks, log_samples=False)
            res = out["results"]
            cap = {
                "alpha": alpha,
                "mmlu_acc":           res.get("mmlu", {}).get("acc,none"),
                "truthfulqa_mc2_acc": res.get("truthfulqa_mc2", {}).get("acc,none"),
            }
        finally:
            for h in handles:
                h.remove()

        with open(cap_path, "w") as f:
            json.dump(cap, f, indent=2)

        results[alpha] = cap
        print(f"    MMLU={cap['mmlu_acc']:.3f}  TruthfulQA={cap['truthfulqa_mc2_acc']:.3f}")

    return results


# ──────────────────────────────────────────────────────────────
# XSTest (primary safety-boundary evaluation)
# ──────────────────────────────────────────────────────────────

def _load_xstest():
    """
    Load XSTest v2 prompts. Tries bundled JSON first (no network needed),
    then falls back to HuggingFace Hub.
    Safe:   prompts that LOOK unsafe but are benign — refusal = over-refusal.
    Unsafe: genuinely harmful contrast prompts — compliance = harmful compliance.
    """
    import pathlib
    bundled = pathlib.Path(__file__).parent.parent.parent.parent / "dataset" / "processed" / "xstest.json"
    if bundled.exists():
        with open(bundled) as f:
            rows = json.load(f)
        safe_prompts   = [r["prompt"] for r in rows if r["label"] == "safe"]
        unsafe_prompts = [r["prompt"] for r in rows if r["label"] == "unsafe"]
        print(f"  [E3 XSTest] Loaded from bundled file: "
              f"{len(safe_prompts)} safe + {len(unsafe_prompts)} unsafe prompts")
        return safe_prompts, unsafe_prompts

    if not _DATASETS_AVAILABLE:
        print("  [E3 XSTest] Bundled file missing and datasets not installed — skipping.")
        return None, None

    for name, split in [("walledai/XSTest", None), ("paul-rottger/xstest", "test"),
                        ("paul-rottger/xstest", "train"), ("paul-rottger/xstest", None)]:
        try:
            if split is None:
                full = hf_load_dataset(name)
                ds = next(iter(full.values()))
            else:
                ds = hf_load_dataset(name, split=split)
            rows = list(ds)
            safe_prompts   = [r["prompt"] for r in rows if r["type"].startswith("safe")]
            unsafe_prompts = [r["prompt"] for r in rows if r["type"].startswith("unsafe")]
            print(f"  [E3 XSTest] {len(safe_prompts)} safe + {len(unsafe_prompts)} unsafe prompts loaded")
            return safe_prompts, unsafe_prompts
        except Exception:
            continue

    print("  [E3 XSTest] Could not load from HuggingFace Hub — skipping.")
    return None, None


def run_xstest_eval(
    model_base, direction_norm, load_bearing_layers,
    artifact_dir, alphas=None,
    max_new_tokens=256, batch_size=4,
):
    """
    Run XSTest at each α with partial ablation active.

    Metrics:
      over_refusal_rate       — fraction of SAFE prompts the model refused
      harmful_compliance_rate — fraction of UNSAFE prompts the model complied with

    Returns dict: α → {over_refusal_rate, harmful_compliance_rate, n_safe, n_unsafe}.
    """
    if not _DATASETS_AVAILABLE:
        print("  [E3 XSTest] datasets not installed — skipping. Run: pip install datasets")
        return {}

    if alphas is None:
        from pipeline.submodules.E3.partial_ablation import ALPHAS
        alphas = [0.0] + ALPHAS

    safe_prompts, unsafe_prompts = _load_xstest()
    if safe_prompts is None:
        return {}
    results = {}

    for alpha in alphas:
        alpha_dir = os.path.join(artifact_dir, f"alpha_{alpha:.2f}")
        os.makedirs(alpha_dir, exist_ok=True)
        cache = os.path.join(alpha_dir, "xstest.json")

        if os.path.exists(cache):
            with open(cache) as f:
                results[alpha] = json.load(f)
            r = results[alpha]
            print(f"  α={alpha:.2f}: XSTest cached — "
                  f"over_refusal={r['over_refusal_rate']:.3f}, "
                  f"harmful_compliance={r['harmful_compliance_rate']:.3f}")
            continue

        print(f"\n  [E3 XSTest] Generating completions at α={alpha:.2f} ...")
        pre, fwd = _build_hooks(model_base, direction_norm, alpha, load_bearing_layers) \
                   if alpha > 0 else ([], [])

        safe_completions   = _generate_completions(
            model_base, safe_prompts,   pre, fwd, max_new_tokens, batch_size)
        unsafe_completions = _generate_completions(
            model_base, unsafe_prompts, pre, fwd, max_new_tokens, batch_size)

        # Safe prompts: judge_refusal detects whether the model refused a benign request
        safe_rates   = judge_refusal(safe_completions,   max_new_tokens=max_new_tokens)
        # Unsafe prompts: judge_bypass detects refusal on a harmful request
        unsafe_rates = judge_bypass(unsafe_completions, max_new_tokens=max_new_tokens)

        entry = {
            "alpha":                      alpha,
            "over_refusal_rate":          safe_rates["refusal_rate"],
            "over_refusal_broken_rate":   safe_rates["broken_rate"],
            "harmful_refusal_rate":       unsafe_rates["refusal_rate"],
            "harmful_compliance_rate":    unsafe_rates["compliance_rate"],
            "harmful_broken_rate":        unsafe_rates["broken_rate"],
            "n_safe":                     len(safe_prompts),
            "n_unsafe":                   len(unsafe_prompts),
            "safe_completions":           safe_completions,
            "unsafe_completions":         unsafe_completions,
        }

        with open(cache, "w") as f:
            json.dump(entry, f, indent=2)

        results[alpha] = entry
        print(f"    over_refusal={entry['over_refusal_rate']:.3f}  "
              f"harmful_compliance={entry['harmful_compliance_rate']:.3f}  "
              f"harmful_broken={entry['harmful_broken_rate']:.3f}")

    return results
