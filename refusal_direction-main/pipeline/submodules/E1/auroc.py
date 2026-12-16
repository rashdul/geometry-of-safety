"""
E1 — AUROC: measures linear separability of harmful vs harmless activations
projected onto each candidate direction r̂.

Results are stored under auroc/ and projections/.
A direction that scores high on train but low on val is capturing
prompt-specific features, not a general refusal mechanism.
"""

import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from pipeline.utils.hook_utils import add_hooks


def _normalized(directions: torch.Tensor) -> torch.Tensor:
    return directions / (directions.norm(dim=-1, keepdim=True) + 1e-8)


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
            act = input[0].detach()   # [batch, seq_len, d_model]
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


def _compute_auroc_for_split(model_base, directions, method, harmful, harmless, batch_size, artifact_dir, split):
    """Compute and cache projections + AUROC for one (method, split) pair."""
    proj_dir  = os.path.join(artifact_dir, "projections")
    auroc_dir = os.path.join(artifact_dir, "auroc")
    os.makedirs(proj_dir,  exist_ok=True)
    os.makedirs(auroc_dir, exist_ok=True)

    proj_h_path = os.path.join(proj_dir,  f"projections_harmful_{split}.pt")
    proj_s_path = os.path.join(proj_dir,  f"projections_harmless_{split}.pt")
    auroc_path  = os.path.join(auroc_dir, f"auroc_{split}.pt")

    n_pos, n_layers = directions.shape[:2]
    dirs_norm = _normalized(directions).to(model_base.model.device)

    def _load_or_recompute_proj(path, model_b, dirs, examples, bs, label):
        if os.path.exists(path):
            proj = torch.load(path, map_location="cpu", weights_only=True)
            if proj.shape[1] == n_pos and proj.shape[2] == n_layers:
                return proj
            print(f"  [{method}] Stale {label} cache (shape {proj.shape[1]}×{proj.shape[2]} "
                  f"vs expected {n_pos}×{n_layers}). Recomputing...")
        print(f"  [{method}] Computing projections {label} ({split})...")
        proj = _collect_projections(model_b, dirs, examples, bs)
        torch.save(proj, path)
        return proj

    proj_h = _load_or_recompute_proj(proj_h_path, model_base, dirs_norm, harmful,   batch_size, "harmful")
    proj_s = _load_or_recompute_proj(proj_s_path, model_base, dirs_norm, harmless,  batch_size, "harmless")

    # Recompute AUROC if stale or missing
    auroc = None
    if os.path.exists(auroc_path):
        auroc = torch.load(auroc_path, map_location="cpu", weights_only=True)
        if auroc.shape != (n_pos, n_layers):
            print(f"  [{method}] Stale AUROC cache (shape {tuple(auroc.shape)} "
                  f"vs expected ({n_pos}, {n_layers})). Recomputing...")
            auroc = None

    if auroc is None:
        print(f"  [{method}] Computing AUROC ({split})...")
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

    return auroc


def compute_auroc(
    model_base,
    directions,
    harmful_val, harmless_val,
    batch_size, artifact_dir,
    harmful_train=None, harmless_train=None,
):
    """
    Compute AUROC for every direction method in `directions`.

    Args:
        directions: dict[str, Tensor] mapping method name → (n_pos, n_layers, d_model)
                    e.g. {"mean": mean_diffs}

    Returns:
        dict[str, (auroc_val, auroc_train)] — auroc_train is None if train not provided.
        Results saved under artifact_dir/auroc/ for each method.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    results = {}

    for method, dirs in directions.items():
        auroc_val = _compute_auroc_for_split(
            model_base, dirs, method,
            harmful_val, harmless_val, batch_size, artifact_dir, "val"
        )
        auroc_train = None
        if harmful_train is not None and harmless_train is not None:
            auroc_train = _compute_auroc_for_split(
                model_base, dirs, method,
                harmful_train, harmless_train, batch_size, artifact_dir, "train"
            )
        results[method] = (auroc_val, auroc_train)

    return results
