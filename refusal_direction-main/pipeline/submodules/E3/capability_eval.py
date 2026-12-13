"""
E3 — Capability Evaluation (MMLU + TruthfulQA MC2).

For each α, registers partial ablation hooks on the model then runs lm-eval.
Requires: pip install lm-eval>=0.4.0

Both benchmarks use log-prob scoring (no generation) so they are fast:
  MMLU         ~14k 4-way MC questions across 57 subjects  (~30 min on 7B)
  TruthfulQA   ~817 MC2 questions                          (~5 min on 7B)

Outputs per α (under artifact_dir/alpha_{α}/capability.json):
    mmlu_acc, truthfulqa_mc2_acc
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

from pipeline.submodules.E3.partial_ablation import _make_partial_pre_hook, _make_partial_output_hook

TASKS = ["mmlu", "truthfulqa_mc2"]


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
        alphas = [0.0] + ALPHAS   # include baseline (no ablation)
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
