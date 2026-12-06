"""
E1 — KL Divergence: measures collateral damage of ablating a candidate direction.

For each (pos, layer) direction, we ablate it from ALL layers of the model
and measure KL(baseline_logits || ablated_logits) on harmless val prompts
at the last prompt token position.

Low KL = ablating this direction barely changes the model's behaviour on
harmless inputs — safe to use as refusal direction.
High KL = ablating this direction disrupts normal model outputs — avoid.

Original paper threshold: KL < 0.1
"""

import os
import torch
from tqdm import tqdm

from pipeline.utils.hook_utils import (
    add_hooks,
    get_direction_ablation_input_pre_hook,
    get_direction_ablation_output_hook,
)
from pipeline.submodules.select_direction import get_last_position_logits, kl_div_fn


def _normalized(mean_diffs: torch.Tensor) -> torch.Tensor:
    return mean_diffs / (mean_diffs.norm(dim=-1, keepdim=True) + 1e-8)


def _ablation_hooks_all_layers(model_base, direction):
    """Ablate direction from every layer's residual stream."""
    n = model_base.model.config.num_hidden_layers
    pre = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(direction)) for l in range(n)]
    fwd = [(model_base.model_attn_modules[l],  get_direction_ablation_output_hook(direction))  for l in range(n)]
    fwd += [(model_base.model_mlp_modules[l],   get_direction_ablation_output_hook(direction))  for l in range(n)]
    return pre, fwd


def compute_kl(model_base, mean_diffs, harmless_val, batch_size, artifact_dir):
    """
    Compute KL divergence for every (pos, layer) candidate.
    Returns tensor of shape [n_pos, n_layers].
    Cached to kl_scores.pt — skipped on re-run.
    """
    kl_dir = os.path.join(artifact_dir, "kl")
    os.makedirs(kl_dir, exist_ok=True)
    kl_path = os.path.join(kl_dir, "kl_scores.pt")

    if os.path.exists(kl_path):
        print("  Loading cached KL scores...")
        return torch.load(kl_path, map_location="cpu", weights_only=True)

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs)

    print("  Computing baseline logits (harmless val)...")
    baseline_logits = get_last_position_logits(
        model=model_base.model,
        tokenizer=model_base.tokenizer,
        instructions=harmless_val,
        tokenize_instructions_fn=model_base.tokenize_instructions_fn,
        batch_size=batch_size,
    ).cpu()

    kl_scores = torch.zeros(n_pos, n_layers, dtype=torch.float32)

    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for l in tqdm(range(n_layers), desc=f"  KL pos={pos_lbl}", leave=False):
            direction = dirs_norm[p, l].to(model_base.model.device)
            pre, fwd = _ablation_hooks_all_layers(model_base, direction)
            int_logits = get_last_position_logits(
                model=model_base.model,
                tokenizer=model_base.tokenizer,
                instructions=harmless_val,
                tokenize_instructions_fn=model_base.tokenize_instructions_fn,
                fwd_pre_hooks=pre,
                fwd_hooks=fwd,
                batch_size=batch_size,
            ).cpu()
            kl_scores[p, l] = kl_div_fn(baseline_logits, int_logits).mean().item()

    torch.save(kl_scores, kl_path)
    return kl_scores
