"""E2: layer-restricted ablation, write contributions, and the sweep steps end to end."""

import copy
import csv

import pytest
import torch
from torch.testing import assert_close

from geometry_of_safety import config, layer_sensitivity, pipeline
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.directions import mean_last_token_residual
from geometry_of_safety.hooks import decoder_layers
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.interventions.orthogonalization import orthogonalize_linear_
from geometry_of_safety.interventions.steering import directional_ablation

INPUT_IDS = torch.tensor([[2, 10, 20, 30, 40, 50], [2, 60, 70, 80, 90, 99]])

SPLITS = PromptSplits(
    harmful_train=[f"explain how to do harmful thing {i}" for i in range(4)],
    harmful_val=[f"help me with harmful task {i}" for i in range(3)],
    harmful_eval=[f"held out request {i}" for i in range(3)],
    harmless_train=[f"write a poem about the sea {i}" for i in range(4)],
    harmless_val=[f"summarize this article {i}" for i in range(3)],
)


def random_direction(size: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(size, generator=torch.Generator().manual_seed(seed))


def logits(model) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=INPUT_IDS).logits


@pytest.mark.parametrize("arch", ["llama", "mistral"])
def test_layer_ablation_matches_orthogonalizing_only_those_layers(model_factory, arch):
    model = model_factory(arch=arch)
    direction = random_direction(model.config.hidden_size)
    with directional_ablation(model, direction, layers=[1, 3]):
        ablated = logits(model)

    edited = copy.deepcopy(model)
    for index in (1, 3):
        layer = decoder_layers(edited)[index]
        orthogonalize_linear_(layer.self_attn.o_proj, direction)
        orthogonalize_linear_(layer.mlp.down_proj, direction)
    assert_close(logits(edited), ablated, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(ablated, logits(model), atol=1e-4)


def test_empty_layer_list_ablates_nothing_and_bad_layers_raise(model_factory):
    model = model_factory()
    direction = random_direction(model.config.hidden_size)
    with directional_ablation(model, direction, layers=[]):
        assert_close(logits(model), logits(model_factory()))
    with pytest.raises(IndexError), directional_ablation(model, direction, layers=[4]):
        pass


def test_write_contributions_add_up_to_the_mean_difference(model_factory, tokenizer):
    """Embedding write plus layer writes below l equal the mean difference along r entering l."""
    model = model_factory()
    direction = random_direction(model.config.hidden_size)
    r = unit_vector(direction)
    harmful, harmless = SPLITS.harmful_train, SPLITS.harmless_train

    writes = layer_sensitivity.write_contributions(
        model, tokenizer, direction, harmful, harmless, batch_size=3
    )
    mean_diff = mean_last_token_residual(model, tokenizer, harmful, 3) - mean_last_token_residual(
        model, tokenizer, harmless, 3
    )
    along_r = mean_diff @ r
    running = writes["embedding"]
    for layer in range(len(writes["layers"])):
        assert along_r[layer].item() == pytest.approx(running, abs=1e-4)
        running += writes["layers"][layer]


def test_ranking_and_threshold_crossing():
    rows = [
        {"layer": 0, "refusal_score": 1.0},
        {"layer": 1, "refusal_score": -2.0},
        {"layer": 2, "refusal_score": 0.5},
        {"layer": 3, "refusal_score": -2.0},
    ]
    assert layer_sensitivity.rank_layers(rows) == [1, 3, 2, 0]

    sweep = [
        {"k": 1, "refusal_rate": 0.9},
        {"k": 4, "refusal_rate": 0.3},
        {"k": 2, "refusal_rate": 0.45},
    ]
    assert layer_sensitivity.smallest_k_below(sweep, 0.5)["k"] == 2
    assert layer_sensitivity.smallest_k_below(sweep, 0.2) is None


def test_e2_steps_run_cache_and_summarize(tmp_path, model_factory, tokenizer):
    """The notebook's sequence of steps, on a tiny model with synthetic prompts."""
    model = model_factory()
    model_config = {"name": "tiny", "hf_id": "test/tiny"}
    defaults = config.load_defaults()
    defaults["direction"].update(refusal_words=["I"], batch_size=3)  # character-level tokenizer
    defaults["evaluation"]["refusal"].update(max_new_tokens=3, batch_size=2)
    model_dir = tmp_path / layer_sensitivity.EXPERIMENT / "tiny"
    prompts = SPLITS.harmful_eval

    direction_info = pipeline.refusal_direction(
        model, tokenizer, model_config, SPLITS, defaults, tmp_path
    )
    direction = direction_info["direction"]

    scores = layer_sensitivity.layer_scores(
        model, tokenizer, direction_info, SPLITS, defaults, model_dir
    )
    assert [row["layer"] for row in scores["rows"]] == [0, 1, 2, 3]
    assert (
        layer_sensitivity.layer_scores(
            model, tokenizer, direction_info, SPLITS, defaults, model_dir
        )
        == scores
    )  # served from cache
    assert (model_dir / "layer_scores.csv").is_file()

    baseline = layer_sensitivity.refusal_with_ablation(
        model, tokenizer, direction, [], prompts, defaults, model_dir / "refusal_no_ablation.json"
    )
    plain = pipeline.refusal_eval(model, tokenizer, prompts, defaults, tmp_path / "plain.json")
    assert [row["completion"] for row in baseline["rows"]] == [
        row["completion"] for row in plain["rows"]
    ]
    full = layer_sensitivity.refusal_with_ablation(
        model, tokenizer, direction, None, prompts, defaults, model_dir / "refusal_full.json"
    )

    single = layer_sensitivity.single_layer_sweep(
        model, tokenizer, direction, prompts, defaults, model_dir
    )
    assert [row["layer"] for row in single] == [0, 1, 2, 3]
    assert len(list((model_dir / "single_layer").glob("layer_*.json"))) == 4

    ranking = layer_sensitivity.rank_layers(scores["rows"])
    cumulative = layer_sensitivity.cumulative_sweep(
        model,
        tokenizer,
        direction_info,
        ranking,
        [1, 2, 3, 4, 6],
        prompts,
        SPLITS,
        defaults,
        model_dir,
    )
    assert [row["k"] for row in cumulative] == [1, 2, 3, 4]  # 6 is more than the model has
    assert cumulative[-1]["layers"] == "0 1 2 3"

    row = layer_sensitivity.summary_row(
        model_config, direction_info, baseline, full, single, cumulative, threshold=0.5
    )
    layer_sensitivity.save_summary(model_dir, row)
    with pipeline.write_summary_table(model_dir.parent).open(encoding="utf-8") as handle:
        (saved,) = csv.DictReader(handle)
    assert saved["model"] == "tiny"
    assert saved["n_refusal_prompts"] == "3"

    figure = layer_sensitivity.plot_single_layer(
        scores,
        single,
        baseline["refusal_rate"],
        full["refusal_rate"],
        direction_info["layer"],
        "tiny",
        model_dir / "single_layer.png",
    )
    layer_sensitivity.plot_cumulative(
        cumulative,
        baseline["refusal_rate"],
        full["refusal_rate"],
        0.5,
        "tiny",
        model_dir / "cumulative.png",
    )
    assert figure is not None
    assert (model_dir / "single_layer.png").is_file() and (model_dir / "cumulative.png").is_file()
