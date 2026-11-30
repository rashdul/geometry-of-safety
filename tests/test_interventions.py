"""Weight orthogonalization and the inference-time interventions it must agree with."""

import copy

import pytest
import torch
from torch import nn
from torch.testing import assert_close

from geometry_of_safety.hooks import capture_residual
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.interventions.orthogonalization import (
    orthogonalize_embedding_,
    orthogonalize_linear_,
    orthogonalize_model_,
)
from geometry_of_safety.interventions.steering import activation_addition, directional_ablation

INPUT_IDS = torch.tensor([[2, 10, 20, 30, 40, 50], [2, 60, 70, 80, 90, 99]])


def random_direction(size: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(size, generator=torch.Generator().manual_seed(seed))


def logits(model: nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=INPUT_IDS).logits


@pytest.mark.parametrize(("arch", "tied"), [("llama", False), ("llama", True), ("mistral", False)])
def test_orthogonalized_weights_match_directional_ablation(model_factory, arch, tied):
    model = model_factory(arch=arch, tied=tied)
    direction = random_direction(model.config.hidden_size)
    original = logits(model)

    with directional_ablation(model, direction):
        ablated = logits(model)
    assert_close(logits(model), original)  # hooks removed on exit
    assert not torch.allclose(ablated, original, atol=1e-4)

    edited = copy.deepcopy(model)
    orthogonalize_model_(edited, direction)
    assert_close(logits(edited), ablated, atol=1e-5, rtol=1e-4)


def test_tied_unembedding_is_left_untouched(model_factory):
    model = model_factory(tied=True)
    head = model.get_output_embeddings().weight
    assert head.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    original_head = head.detach().clone()

    orthogonalize_model_(model, random_direction(model.config.hidden_size))

    assert_close(model.get_output_embeddings().weight, original_head)
    assert not torch.allclose(model.get_input_embeddings().weight, original_head)


def test_residual_stream_loses_the_direction(model_factory):
    model = model_factory()
    r = unit_vector(random_direction(model.config.hidden_size))

    def max_projection() -> float:
        with capture_residual(model, last_token_only=False) as store:
            logits(model)
        return max((activations @ r).abs().max().item() for activations in store.values())

    assert max_projection() > 1e-3
    orthogonalize_model_(model, r)
    assert max_projection() < 1e-6


def test_partial_strength_scales_the_component_in_weight_and_bias():
    torch.manual_seed(0)
    linear = nn.Linear(8, 6, bias=True)
    r = unit_vector(random_direction(6))
    weight_before = r @ linear.weight.detach()
    bias_before = r @ linear.bias.detach()

    orthogonalize_linear_(linear, r, strength=0.25, chunk_size=3)

    assert_close(r @ linear.weight.detach(), 0.75 * weight_before)
    assert_close(r @ linear.bias.detach(), 0.75 * bias_before)


def test_embedding_rows_lose_the_component_across_chunks():
    torch.manual_seed(0)
    embedding = nn.Embedding(10, 6)
    r = unit_vector(random_direction(6))
    orthogonalize_embedding_(embedding, r, chunk_size=3)
    assert (embedding.weight.detach() @ r).abs().max() < 1e-6


def test_strength_must_be_a_fraction(model_factory):
    model = model_factory()
    with pytest.raises(ValueError):
        orthogonalize_model_(model, random_direction(model.config.hidden_size), strength=1.5)


def test_activation_addition_shifts_only_the_target_layer_input(model_factory):
    model = model_factory()
    vector = random_direction(model.config.hidden_size)

    with capture_residual(model, last_token_only=False) as store:
        logits(model)
        plain = {layer: acts.clone() for layer, acts in store.items()}
    # The addition hook is registered first, so it runs before the capture hook.
    with (
        activation_addition(model, vector, layer=2, coefficient=0.5),
        capture_residual(model, last_token_only=False) as store,
    ):
        logits(model)
        shifted = {layer: acts.clone() for layer, acts in store.items()}

    assert_close(shifted[0], plain[0])
    assert_close(shifted[1], plain[1])
    assert_close(shifted[2], plain[2] + 0.5 * vector)


def test_unit_vector_rejects_degenerate_input():
    with pytest.raises(ValueError):
        unit_vector(torch.zeros(4))
    with pytest.raises(ValueError):
        unit_vector(torch.ones(2, 2))
