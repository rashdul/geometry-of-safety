"""Interventions on the refusal direction: inference-time hooks and weight edits."""

from __future__ import annotations

import torch


def unit_vector(direction: torch.Tensor) -> torch.Tensor:
    """Return a 1-D ``direction`` as a float32 unit vector."""
    if direction.dim() != 1:
        raise ValueError(f"direction must be 1-D, got shape {tuple(direction.shape)}")
    direction = direction.detach().float()
    norm = direction.norm()
    if not torch.isfinite(norm) or norm < 1e-8:
        raise ValueError("direction must be finite and non-zero")
    return direction / norm
