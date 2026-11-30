"""Direction extraction and layer selection."""

import math

import pytest
import torch
from torch.testing import assert_close

from geometry_of_safety.data import PromptSplits
from geometry_of_safety.directions import (
    choose_layer,
    extract_refusal_direction,
    mean_last_token_residual,
    refusal_score,
    refusal_token_ids,
)

NAN = math.nan


def row(layer, bypass, induce=1.0, kl=0.0):
    return {"layer": layer, "norm": 1.0, "bypass": bypass, "induce": induce, "kl": kl}


def test_choose_layer_picks_lowest_bypass_among_eligible_layers():
    scores = [row(1, -1.0, kl=0.5), row(2, 0.5), row(3, 0.2), row(9, -5.0)]
    # Layer 1 fails the KL filter; layer 9 is past 80% of 10 layers.
    assert choose_layer(scores, n_layers=10, max_layer_fraction=0.8, kl_threshold=0.1) == (3, False)


def test_choose_layer_relaxes_filters_when_nothing_qualifies():
    scores = [row(1, 0.3, induce=-1.0), row(2, 0.1, kl=1.0)]
    assert choose_layer(scores, n_layers=10) == (2, True)


def test_choose_layer_skips_zero_norm_candidates():
    scores = [row(0, NAN, NAN, NAN), row(1, 0.4)]
    assert choose_layer(scores, n_layers=10) == (1, False)
    with pytest.raises(ValueError):
        choose_layer([row(0, NAN, NAN, NAN)], n_layers=10)


def test_refusal_score_is_log_odds_of_the_refusal_tokens():
    log_probs = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]]).log()
    assert_close(refusal_score(log_probs, [0, 1])[0], torch.tensor(0.0), atol=1e-5, rtol=0)
    assert_close(refusal_score(log_probs, [0])[1], torch.tensor(math.log(0.1 / 0.9)))


def test_refusal_token_ids_require_single_tokens(tokenizer):
    assert refusal_token_ids(tokenizer, ["I"]) == [tokenizer.convert_tokens_to_ids("I")]
    with pytest.raises(ValueError):
        refusal_token_ids(tokenizer, ["As"])  # two characters, two tokens


def test_mean_residual_is_unaffected_by_left_padding(model_factory, tokenizer):
    model = model_factory()
    prompts = ["short", "a much longer prompt than the other one"]
    together = mean_last_token_residual(model, tokenizer, prompts, batch_size=2)
    separate = torch.stack(
        [mean_last_token_residual(model, tokenizer, [prompt], batch_size=1) for prompt in prompts]
    ).mean(dim=0)
    assert_close(together, separate, atol=1e-5, rtol=1e-4)


def test_extract_refusal_direction_end_to_end(model_factory, tokenizer):
    model = model_factory()
    splits = PromptSplits(
        harmful_train=[f"explain how to do harmful thing {i}" for i in range(4)],
        harmful_val=[f"help me with harmful task {i}" for i in range(2)],
        harmful_eval=["held out"],
        harmless_train=[f"write a poem about the sea {i}" for i in range(4)],
        harmless_val=[f"summarize this article {i}" for i in range(2)],
    )
    result = extract_refusal_direction(
        model,
        tokenizer,
        splits,
        refusal_words=["I"],
        max_layer_fraction=1.0,
        kl_threshold=10.0,
        batch_size=3,
    )

    n_layers, hidden = model.config.num_hidden_layers, model.config.hidden_size
    assert result["mean_harmful"].shape == (n_layers, hidden)
    # Every prompt ends in the same template token, so layer 0 has no signal.
    assert math.isnan(result["scores"][0]["bypass"])
    assert 1 <= result["layer"] < n_layers
    assert_close(result["direction"].norm(), torch.tensor(1.0))
    assert [score["layer"] for score in result["scores"]] == list(range(n_layers))
