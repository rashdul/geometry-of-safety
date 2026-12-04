"""Residual stream access for Llama-style decoder models.

The residual stream is written to by the token embedding and, in every decoder
layer, by the attention output projection (``self_attn.o_proj``) and the MLP
output projection (``mlp.down_proj``). Llama, Mistral, and Qwen2 share this layout.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

ForwardHook = Callable[[nn.Module, tuple, Any], Any]
PreHook = Callable[[nn.Module, tuple, dict], Any]


def base_model(model: nn.Module) -> nn.Module:
    """Return the decoder stack of a causal LM (e.g. ``LlamaModel`` inside ``LlamaForCausalLM``)."""
    for candidate in (model, getattr(model, "model", None)):
        if candidate is not None and isinstance(getattr(candidate, "layers", None), nn.ModuleList):
            return candidate
    raise ValueError(f"Unsupported architecture {type(model).__name__}: no decoder layers found")


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    return base_model(model).layers


def residual_writers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Modules whose outputs are added to the residual stream, embedding first."""
    writers: list[tuple[str, nn.Module]] = [("embed_tokens", model.get_input_embeddings())]
    for i, layer in enumerate(decoder_layers(model)):
        try:
            writers.append((f"layers.{i}.self_attn.o_proj", layer.self_attn.o_proj))
            writers.append((f"layers.{i}.mlp.down_proj", layer.mlp.down_proj))
        except AttributeError as error:
            raise ValueError(
                f"Layer {i} of {type(model).__name__} has no self_attn.o_proj or mlp.down_proj"
            ) from error
    return writers


def layer_writers(model: nn.Module, layers: Iterable[int]) -> list[tuple[str, nn.Module]]:
    """The attention and MLP output projections of the given decoder layers (no embedding)."""
    n_layers = len(decoder_layers(model))
    chosen = {int(layer) for layer in layers}
    out_of_range = sorted(layer for layer in chosen if not 0 <= layer < n_layers)
    if out_of_range:
        raise IndexError(f"layers {out_of_range} are out of range for a {n_layers}-layer model")
    keep = {
        f"layers.{layer}.{suffix}"
        for layer in chosen
        for suffix in ("self_attn.o_proj", "mlp.down_proj")
    }
    return [(name, module) for name, module in residual_writers(model) if name in keep]


def hidden_states_from_inputs(args: tuple, kwargs: dict) -> torch.Tensor:
    """The residual stream passed to a decoder layer, whether positional or by keyword."""
    return args[0] if args else kwargs["hidden_states"]


def replace_hidden_states(args: tuple, kwargs: dict, hidden: torch.Tensor) -> tuple[tuple, dict]:
    if args:
        return (hidden, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden}


@contextmanager
def attached(
    forward_hooks: Sequence[tuple[nn.Module, ForwardHook]] = (),
    pre_hooks: Sequence[tuple[nn.Module, PreHook]] = (),
) -> Iterator[None]:
    """Register hooks for the duration of the block. Pre-hooks also receive kwargs."""
    handles = []
    try:
        for module, hook in forward_hooks:
            handles.append(module.register_forward_hook(hook))
        for module, hook in pre_hooks:
            handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_residual(
    model: nn.Module, last_token_only: bool = True
) -> Iterator[dict[int, torch.Tensor]]:
    """Record the residual stream entering each decoder layer.

    After every forward pass, ``store[i]`` holds layer ``i``'s input as float32,
    shaped ``[batch, d_model]`` when ``last_token_only`` (inputs must be left-padded
    so position -1 is the final real token), otherwise ``[batch, seq, d_model]``.
    """
    store: dict[int, torch.Tensor] = {}

    def make_hook(index: int) -> PreHook:
        def hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
            hidden = hidden_states_from_inputs(args, kwargs)
            store[index] = (hidden[:, -1] if last_token_only else hidden).detach().float()

        return hook

    pre_hooks = [(layer, make_hook(i)) for i, layer in enumerate(decoder_layers(model))]
    with attached(pre_hooks=pre_hooks):
        yield store
