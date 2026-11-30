"""Weight orthogonalization (abliteration).

Every matrix that writes to the residual stream is edited so that its outputs have
no component along the unit direction r:

* linear layers (``o_proj``, ``down_proj``), weight [d_model, d_in]:  W <- W - s * r r^T W
* token embedding, weight [vocab, d_model]:                           E <- E - s * E r r^T

with strength s = 1 for full abliteration. The proposal writes the update as
W <- W - (W r) r^T, which is the same edit for weights stored as [d_in, d_model];
PyTorch stores linear weights as [d_out, d_in], hence the transpose above.

At s = 1 the edited model computes what the unedited model computes under
``directional_ablation``, up to floating-point rounding. Edits run in float32 in
chunks and are cast back to the weight dtype.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from geometry_of_safety.hooks import capture_residual, residual_writers
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.models import batched, encode, format_instructions, forward_last_hidden

CHUNK_SIZE = 4096


def _check_weight(weight: torch.Tensor, name: str) -> None:
    if not weight.is_floating_point():
        raise TypeError(f"{name}: cannot orthogonalize {weight.dtype} weights (quantized model?)")


def _check_strength(strength: float) -> None:
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")


@torch.no_grad()
def orthogonalize_linear_(
    linear: nn.Linear, direction: torch.Tensor, strength: float = 1.0, chunk_size: int = CHUNK_SIZE
) -> None:
    """In place: remove ``strength`` of the direction from the layer's outputs (and bias)."""
    _check_strength(strength)
    weight = linear.weight
    _check_weight(weight, "linear")
    r = unit_vector(direction).to(weight.device)
    if weight.shape[0] != r.shape[0]:
        raise ValueError(f"output dim {weight.shape[0]} does not match direction dim {r.shape[0]}")
    for start in range(0, weight.shape[1], chunk_size):
        block = weight[:, start : start + chunk_size].float()
        block -= strength * torch.outer(r, r @ block)
        weight[:, start : start + chunk_size].copy_(block.to(weight.dtype))
    if linear.bias is not None:
        bias = linear.bias.float()
        linear.bias.copy_((bias - strength * (r @ bias) * r).to(linear.bias.dtype))


@torch.no_grad()
def orthogonalize_embedding_(
    embedding: nn.Embedding,
    direction: torch.Tensor,
    strength: float = 1.0,
    chunk_size: int = CHUNK_SIZE,
) -> None:
    """In place: remove ``strength`` of the direction from every embedding row."""
    _check_strength(strength)
    weight = embedding.weight
    _check_weight(weight, "embedding")
    r = unit_vector(direction).to(weight.device)
    if weight.shape[1] != r.shape[0]:
        raise ValueError(
            f"embedding dim {weight.shape[1]} does not match direction dim {r.shape[0]}"
        )
    for start in range(0, weight.shape[0], chunk_size):
        block = weight[start : start + chunk_size].float()
        block -= strength * torch.outer(block @ r, r)
        weight[start : start + chunk_size].copy_(block.to(weight.dtype))


@torch.no_grad()
def untie_output_embeddings_(model: nn.Module) -> None:
    """Give the unembedding its own copy of the weights if it shares them with the embedding.

    Otherwise editing the embedding would also edit the unembedding, which
    directional ablation leaves untouched.
    """
    output = model.get_output_embeddings()
    if output is None:
        return
    if output.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        output.weight = nn.Parameter(output.weight.detach().clone(), requires_grad=False)
        model.config.tie_word_embeddings = False


@torch.no_grad()
def orthogonalize_model_(model: nn.Module, direction: torch.Tensor, strength: float = 1.0) -> None:
    """In place: orthogonalize every residual-stream writer against ``direction``."""
    _check_strength(strength)
    untie_output_embeddings_(model)
    for name, module in residual_writers(model):
        if isinstance(module, nn.Embedding):
            orthogonalize_embedding_(module, direction, strength)
        elif isinstance(module, nn.Linear):
            orthogonalize_linear_(module, direction, strength)
        else:
            raise TypeError(f"{name}: cannot orthogonalize a {type(module).__name__}")


@torch.inference_mode()
def max_residual_alignment(
    model: nn.Module,
    tokenizer,
    instructions: Sequence[str],
    direction: torch.Tensor,
    batch_size: int = 32,
) -> float:
    """Largest |cos(x, r)| between ``direction`` and the last-token residual entering any layer.

    Close to zero after full orthogonalization. Low-precision weights keep it from
    being exactly zero.
    """
    r = unit_vector(direction)
    worst = 0.0
    with capture_residual(model) as store:
        for batch in batched(format_instructions(tokenizer, instructions), batch_size):
            encoded = encode(tokenizer, batch)
            forward_last_hidden(model, encoded["input_ids"], encoded["attention_mask"])
            for activations in store.values():
                cosine = (activations @ r.to(activations.device)).abs() / activations.norm(
                    dim=-1
                ).clamp_min(1e-12)
                worst = max(worst, cosine.max().item())
    return worst
