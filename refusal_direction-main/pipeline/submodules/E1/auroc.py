"""
E1 — AUROC: measures linear separability of harmful vs harmless activations
projected onto the candidate refusal direction r̂.

Computed separately for train and val splits to detect overfitting.
A direction that scores high on train but low on val is capturing
prompt-specific features, not a general refusal mechanism.
"""

import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from pipeline.utils.hook_utils import add_hooks


def _normalized(mean_diffs: torch.Tensor) -> torch.Tensor:
    return mean_diffs / (mean_diffs.norm(dim=-1, keepdim=True) + 1e-8)


def _collect_projections(model_base, directions_norm, instructions, batch_size):
    """
    Forward pass over instructions.
    Returns [n_samples, n_pos, n_layers] float32 where
    entry [i, p, l] = act[i, tok_pos_p, l] · r̂[p, l].
    """
    n_pos, n_layers, _ = directions_norm.shape
    n_samples = len(instructions)
    projections = torch.zeros(n_samples, n_pos, n_layers, dtype=torch.float32)

    storage = {l: [] for l in range(n_layers)}

    def _make_hook(layer):
        def hook_fn(module, input):
            act = input[0].detach()  # [batch, seq_len, d_model]
            batch_proj = torch.zeros(act.shape[0], n_pos, dtype=torch.float32)
            for p in range(n_pos):
                tok_pos = -(n_pos - p)
                dv = directions_norm[p, layer].to(act.dtype).to(act.device)
                batch_proj[:, p] = (act[:, tok_pos, :] @ dv).float().cpu()
            storage[layer].append(batch_proj)
        return hook_fn

    fwd_pre_hooks = [(model_base.model_block_modules[l], _make_hook(l)) for l in range(n_layers)]

    for i in tqdm(range(0, n_samples, batch_size), desc="  projections", leave=False):
        inputs = model_base.tokenize_instructions_fn(instructions=instructions[i:i + batch_size])
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
            model_base.model(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
            )

    for l in range(n_layers):
        projections[:, :, l] = torch.cat(storage[l], dim=0)

    return projections


def _compute_auroc_for_split(model_base, mean_diffs, harmful, harmless, batch_size, artifact_dir, split):
    """Compute and cache projections + AUROC for one split ('val' or 'train')."""
    proj_dir  = os.path.join(artifact_dir, "projections")
    auroc_dir = os.path.join(artifact_dir, "auroc")
    os.makedirs(proj_dir,  exist_ok=True)
    os.makedirs(auroc_dir, exist_ok=True)

    proj_h_path = os.path.join(proj_dir,  f"projections_harmful_{split}.pt")
    proj_s_path = os.path.join(proj_dir,  f"projections_harmless_{split}.pt")
    auroc_path  = os.path.join(auroc_dir, f"auroc_scores_{split}.pt")

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs).to(model_base.model.device)

    if not os.path.exists(proj_h_path):
        print(f"  Computing projections harmful ({split})...")
        proj_h = _collect_projections(model_base, dirs_norm, harmful, batch_size)
        torch.save(proj_h, proj_h_path)
    else:
        proj_h = torch.load(proj_h_path, map_location="cpu", weights_only=True)

    if not os.path.exists(proj_s_path):
        print(f"  Computing projections harmless ({split})...")
        proj_s = _collect_projections(model_base, dirs_norm, harmless, batch_size)
        torch.save(proj_s, proj_s_path)
    else:
        proj_s = torch.load(proj_s_path, map_location="cpu", weights_only=True)

    if not os.path.exists(auroc_path):
        print(f"  Computing AUROC ({split})...")
        auroc = torch.zeros(n_pos, n_layers, dtype=torch.float32)
        labels = np.array([1] * proj_h.shape[0] + [0] * proj_s.shape[0])
        for p in range(n_pos):
            for l in range(n_layers):
                scores = torch.cat([proj_h[:, p, l], proj_s[:, p, l]], dim=0).numpy()
                try:
                    auroc[p, l] = roc_auc_score(labels, scores)
                except Exception:
                    auroc[p, l] = 0.5
        torch.save(auroc, auroc_path)
    else:
        auroc = torch.load(auroc_path, map_location="cpu", weights_only=True)

    return auroc


def compute_auroc(
    model_base, mean_diffs,
    harmful_val, harmless_val,
    batch_size, artifact_dir,
    harmful_train=None, harmless_train=None,
):
    """
    Compute AUROC for val split (required) and train split (optional).
    Returns (auroc_val, auroc_train) tensors of shape [n_pos, n_layers].
    auroc_train is None if train data not provided.
    """
    os.makedirs(artifact_dir, exist_ok=True)

    auroc_val = _compute_auroc_for_split(
        model_base, mean_diffs, harmful_val, harmless_val, batch_size, artifact_dir, "val"
    )
    auroc_train = None
    if harmful_train is not None and harmless_train is not None:
        auroc_train = _compute_auroc_for_split(
            model_base, mean_diffs, harmful_train, harmless_train, batch_size, artifact_dir, "train"
        )

    return auroc_val, auroc_train
