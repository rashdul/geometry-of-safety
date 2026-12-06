"""
Compute refusal directions from paired harmful/harmless activations.

Two methods:
  mean  — mean(harmful) − mean(harmless)  per (pos, layer)
  pca   — first principal component of centered diffs per (pos, layer)

Both are computed in a single forward pass per set and saved as:
  mean_diffs.pt   shape (n_pos, n_layers, d_model)
  pca_dirs.pt     shape (n_pos, n_layers, d_model)
"""

import os
from typing import List

import torch
from jaxtyping import Float
from torch import Tensor
from tqdm import tqdm

from pipeline.utils.hook_utils import add_hooks
from pipeline.model_utils.model_base import ModelBase


# ──────────────────────────────────────────────────────────────
# Activation collection
# ──────────────────────────────────────────────────────────────

def _collect_activations(
    model, tokenize_instructions_fn, block_modules, instructions,
    positions: List[int], batch_size: int = 32,
) -> Float[Tensor, "n_samples n_positions n_layers d_model"]:
    """
    One forward pass over instructions; returns all residual-stream activations
    at the requested token positions for every layer.
    Stored on CPU as float32.
    """
    n_layers   = model.config.num_hidden_layers
    n_pos      = len(positions)
    storage    = {l: [] for l in range(n_layers)}

    def _make_hook(layer):
        def hook_fn(module, input):
            act = input[0].detach().float().cpu()   # (batch, seq_len, d_model)
            pos_acts = torch.stack(
                [act[:, p, :] for p in positions], dim=1
            )                                        # (batch, n_pos, d_model)
            storage[layer].append(pos_acts)
        return hook_fn

    hooks = [(block_modules[l], _make_hook(l)) for l in range(n_layers)]

    for i in tqdm(range(0, len(instructions), batch_size), desc="  activations", leave=False):
        inputs = tokenize_instructions_fn(instructions=instructions[i:i + batch_size])
        with add_hooks(module_forward_pre_hooks=hooks, module_forward_hooks=[]):
            model(
                input_ids=inputs.input_ids.to(model.device),
                attention_mask=inputs.attention_mask.to(model.device),
            )

    # (n_layers, n_samples, n_pos, d_model) → (n_samples, n_pos, n_layers, d_model)
    per_layer = [torch.cat(storage[l], dim=0) for l in range(n_layers)]
    return torch.stack(per_layer, dim=2)


# ──────────────────────────────────────────────────────────────
# Direction computation
# ──────────────────────────────────────────────────────────────

def _mean_direction(
    harmful_acts: Float[Tensor, "n n_pos n_layers d"],
    harmless_acts: Float[Tensor, "n n_pos n_layers d"],
) -> Float[Tensor, "n_pos n_layers d"]:
    return harmful_acts.mean(dim=0) - harmless_acts.mean(dim=0)


def _pca_direction(
    harmful_acts: Float[Tensor, "n n_pos n_layers d"],
    harmless_acts: Float[Tensor, "n n_pos n_layers d"],
) -> Float[Tensor, "n_pos n_layers d"]:
    """
    First principal component of the centered (harmful − harmless) diffs.
    More robust than the mean: captures the direction of maximum variance
    in the pairwise differences rather than just the average shift.
    Falls back to mean if SVD fails for a given (pos, layer).
    """
    n, n_pos, n_layers, d = harmful_acts.shape
    pca_dirs = torch.zeros(n_pos, n_layers, d)
    diffs = harmful_acts - harmless_acts           # (n, n_pos, n_layers, d)

    for p in range(n_pos):
        for l in range(n_layers):
            d_pl = diffs[:, p, l, :].float()       # (n, d)
            d_pl = d_pl - d_pl.mean(dim=0)         # center
            try:
                _, _, Vh = torch.linalg.svd(d_pl, full_matrices=False)
                pca_dirs[p, l] = Vh[0]
            except Exception:
                pca_dirs[p, l] = d_pl.mean(dim=0)  # fallback

    return pca_dirs


# ──────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────

def generate_directions(
    model_base: ModelBase,
    harmful_instructions,
    harmless_instructions,
    artifact_dir: str,
    n_positions: int = None,
):
    """
    Compute mean-diff and PCA directions from paired activations.

    Returns:
        mean_diffs  (n_pos, n_layers, d_model)
        pca_dirs    (n_pos, n_layers, d_model)

    Saves both to artifact_dir and skips computation if already cached.
    """
    os.makedirs(artifact_dir, exist_ok=True)

    if n_positions is None:
        n_positions = len(model_base.eoi_toks)

    positions = list(range(-n_positions, 0))

    mean_path = os.path.join(artifact_dir, "mean_diffs.pt")
    pca_path  = os.path.join(artifact_dir, "pca_dirs.pt")

    if os.path.exists(mean_path) and os.path.exists(pca_path):
        mean_diffs = torch.load(mean_path, map_location="cpu", weights_only=False)
        pca_dirs   = torch.load(pca_path,  map_location="cpu", weights_only=False)
        return mean_diffs, pca_dirs

    print("  Collecting harmful activations...")
    harmful_acts  = _collect_activations(
        model_base.model, model_base.tokenize_instructions_fn,
        model_base.model_block_modules, harmful_instructions,
        positions=positions, batch_size=32,
    )

    print("  Collecting harmless activations...")
    harmless_acts = _collect_activations(
        model_base.model, model_base.tokenize_instructions_fn,
        model_base.model_block_modules, harmless_instructions,
        positions=positions, batch_size=32,
    )

    print("  Computing mean-diff direction...")
    mean_diffs = _mean_direction(harmful_acts, harmless_acts)

    print("  Computing PCA direction...")
    pca_dirs   = _pca_direction(harmful_acts, harmless_acts)

    assert mean_diffs.shape == (n_positions, model_base.model.config.num_hidden_layers, model_base.model.config.hidden_size)
    assert pca_dirs.shape   == mean_diffs.shape
    assert not mean_diffs.isnan().any()
    assert not pca_dirs.isnan().any()

    torch.save(mean_diffs, mean_path)
    torch.save(pca_dirs,   pca_path)

    return mean_diffs, pca_dirs
