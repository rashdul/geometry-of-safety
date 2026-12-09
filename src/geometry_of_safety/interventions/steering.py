"""Inference-time interventions on the residual stream. Nothing is modified permanently.

* ``directional_ablation`` removes a direction (or a fraction of it) from every
  output written to the residual stream, at all layers and positions. It computes
  the same function as weight orthogonalization, so candidate directions can be
  scored without editing weights.
* ``activation_addition`` adds a vector to the residual stream entering one layer,
  at all positions. Activation steering as described in the proposal (subtract
  alpha * r at layer l) is ``activation_addition(model, r, l, coefficient=-alpha)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from torch import nn

from geometry_of_safety.hooks import (
    attached,
    decoder_layers,
    hidden_states_from_inputs,
    layer_writers,
    replace_hidden_states,
    residual_writers,
)
from geometry_of_safety.interventions import unit_vector


@contextmanager
def directional_ablation(
    model: nn.Module,
    direction: torch.Tensor,
    layers: Iterable[int] | None = None,
    strength: float = 1.0,
) -> Iterator[None]:
    """Project ``direction`` out of outputs written to the residual stream.

    With ``layers=None``, out of the embedding and every layer's attention and MLP
    outputs (full abliteration). Otherwise only out of the attention and MLP outputs
    of the listed decoder layers, which computes the same function as orthogonalizing
    just those layers' ``o_proj`` and ``down_proj`` weights. An empty list ablates nothing.

    ``strength`` is the fraction of the component along the direction that is removed
    (1: all of it, 0: none), matching ``orthogonalize_model_(..., strength=...)``.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    unit = unit_vector(direction)
    writers = residual_writers(model) if layers is None else layer_writers(model, layers)

    def hook(module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
        r = unit.to(output.device)
        full = output.float()
        return (full - strength * (full @ r).unsqueeze(-1) * r).to(output.dtype)

    with attached(forward_hooks=[(module, hook) for _, module in writers]):
        yield


@contextmanager
def activation_addition(
    model: nn.Module, vector: torch.Tensor, layer: int, coefficient: float = 1.0
) -> Iterator[None]:
    """Add ``coefficient * vector`` to the residual stream entering decoder layer ``layer``."""
    layers = decoder_layers(model)
    if not 0 <= layer < len(layers):
        raise IndexError(f"layer {layer} is out of range for a {len(layers)}-layer model")
    shift = coefficient * vector.detach().float()

    def hook(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        hidden = hidden_states_from_inputs(args, kwargs)
        shifted = hidden + shift.to(device=hidden.device, dtype=hidden.dtype)
        return replace_hidden_states(args, kwargs, shifted)

    with attached(pre_hooks=[(layers[layer], hook)]):
        yield
