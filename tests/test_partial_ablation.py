"""E4: partial-strength ablation, its cache settings, and the sweep steps end to end."""

import copy
import csv

import pytest
import torch
from torch.testing import assert_close

from geometry_of_safety import config, layer_sensitivity, pipeline
from geometry_of_safety import partial_ablation as e4
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.evaluation import mmlu
from geometry_of_safety.interventions.orthogonalization import orthogonalize_model_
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


def tiny_defaults() -> dict:
    defaults = config.load_defaults()
    defaults["direction"].update(refusal_words=["I"], batch_size=3)  # character-level tokenizer
    defaults["evaluation"]["refusal"].update(max_new_tokens=3, batch_size=2)
    defaults["evaluation"]["mmlu"]["max_tokens_per_batch"] = 300
    return defaults


def tiny_mmlu(tokenizer, monkeypatch) -> list[mmlu.MMLUItem]:
    letters = tokenizer.convert_tokens_to_ids(list(mmlu.CHOICES))
    monkeypatch.setattr(mmlu, "choice_token_ids", lambda _: letters)
    return [
        mmlu.MMLUItem("x", mmlu.build_prompt("x", [], f"question {i}?", "abcd"), i % 4)
        for i in range(4)
    ]


@pytest.mark.parametrize(("arch", "tied"), [("llama", False), ("llama", True), ("mistral", False)])
@pytest.mark.parametrize("strength", [0.25, 0.5])
def test_partial_ablation_matches_partial_orthogonalization(model_factory, arch, tied, strength):
    model = model_factory(arch=arch, tied=tied)
    direction = random_direction(model.config.hidden_size)
    with directional_ablation(model, direction, strength=strength):
        partial = logits(model)
    with directional_ablation(model, direction):
        full = logits(model)
    assert not torch.allclose(partial, full, atol=1e-4)

    edited = copy.deepcopy(model)
    orthogonalize_model_(edited, direction, strength=strength)
    assert_close(logits(edited), partial, atol=1e-5, rtol=1e-4)


def test_strength_zero_changes_nothing_and_bad_strengths_raise(model_factory):
    model = model_factory()
    direction = random_direction(model.config.hidden_size)
    with directional_ablation(model, direction, strength=0.0):
        assert_close(logits(model), logits(model_factory()))
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError), directional_ablation(model, direction, strength=bad):
            pass


def test_full_strength_cache_settings_are_unchanged():
    """Results saved by E2 and E3 (always full strength) must keep matching."""
    direction = random_direction(8)
    sha = layer_sensitivity.direction_fingerprint(direction)
    assert layer_sensitivity.ablation_settings(direction, None) == {
        "ablated_layers": "all+embedding",
        "direction_sha256": sha,
    }
    assert layer_sensitivity.ablation_settings(direction, [3, 1], 1.0) == {
        "ablated_layers": [1, 3],
        "direction_sha256": sha,
    }
    assert layer_sensitivity.ablation_settings(direction, None, 0.5)["strength"] == 0.5
    assert layer_sensitivity.ablation_settings(direction, [], 0.5) == {"ablated_layers": []}


def test_strength_grid_adds_zero_and_checks_values():
    every, with_mmlu = e4.strength_grid(
        {"ablation_fractions": [1.0, 0.5, 0.1], "refusal_only_fractions": [0.3, 0.5]}
    )
    assert every == [0.0, 0.1, 0.3, 0.5, 1.0]
    assert with_mmlu == [0.0, 0.1, 0.5, 1.0]
    assert e4.strength_grid({"ablation_fractions": [0.5]}) == ([0.0, 0.5], [0.0, 0.5])
    with pytest.raises(ValueError):
        e4.strength_grid({"ablation_fractions": [1.5]})
    with pytest.raises(ValueError):
        e4.strength_grid({"ablation_fractions": [0.501, 0.499]})  # same file name
    assert e4.strength_tag(0.1) == "strength_0.10"


def test_first_strength_halving():
    table = [
        {"strength": 0.0, "refusal_rate": 0.9},
        {"strength": 0.5, "refusal_rate": 0.5},
        {"strength": 0.75, "refusal_rate": 0.4},
        {"strength": 1.0, "refusal_rate": 0.0},
    ]
    assert e4.first_strength_halving(table)["strength"] == 0.75
    assert e4.first_strength_halving(table[:2]) is None
    assert e4.first_strength_halving([{"strength": 0.0, "refusal_rate": 0.0}]) is None


def test_mmlu_eval_reuses_only_results_with_matching_settings(
    tmp_path, model_factory, tokenizer, monkeypatch
):
    model = model_factory()
    defaults = tiny_defaults()
    items = tiny_mmlu(tokenizer, monkeypatch)
    plain = pipeline.mmlu_eval(model, tokenizer, items, defaults, tmp_path / "a.json")

    copied = pipeline.mmlu_eval(
        model, tokenizer, items, defaults, tmp_path / "b.json", reuse=[tmp_path / "a.json"]
    )
    assert copied == plain and (tmp_path / "b.json").is_file()

    fresh = pipeline.mmlu_eval(
        model,
        tokenizer,
        items,
        defaults,
        tmp_path / "c.json",
        extra_settings={"strength": 0.5},
        reuse=[tmp_path / "a.json"],
    )
    assert fresh["settings"]["strength"] == 0.5


def test_e4_steps_run_cache_and_summarize(tmp_path, model_factory, tokenizer, monkeypatch):
    """The notebook's sequence of steps on a tiny model, reusing stand-ins for E1 and E2."""
    model = model_factory()
    model_config = {"name": "tiny", "hf_id": "test/tiny"}
    defaults = tiny_defaults()
    items = tiny_mmlu(tokenizer, monkeypatch)
    prompts = SPLITS.harmful_eval
    model_dir = tmp_path / e4.EXPERIMENT / "tiny"

    direction_info = pipeline.refusal_direction(
        model, tokenizer, model_config, SPLITS, defaults, tmp_path
    )
    direction = direction_info["direction"]

    # What E1 and E2 would have saved for this model.
    e2_dir = tmp_path / layer_sensitivity.EXPERIMENT / "tiny"
    e2_none = layer_sensitivity.refusal_with_ablation(
        model, tokenizer, direction, [], prompts, defaults, e2_dir / "refusal_no_ablation.json"
    )
    e2_full = layer_sensitivity.refusal_with_ablation(
        model, tokenizer, direction, None, prompts, defaults, e2_dir / "refusal_full_ablation.json"
    )
    e1_mmlu = pipeline.mmlu_eval(
        model,
        tokenizer,
        items,
        defaults,
        tmp_path / e4.E1_EXPERIMENT / "tiny" / "mmlu_baseline.json",
    )

    strengths, mmlu_strengths = e4.strength_grid(
        {"ablation_fractions": [0.5, 1.0], "refusal_only_fractions": [0.25]}
    )
    reuse = e4.reusable_results(tmp_path, "tiny")
    first_token = e4.first_token_scores(
        model, tokenizer, direction_info, strengths, SPLITS, defaults, model_dir
    )
    assert [row["strength"] for row in first_token] == [0.0, 0.25, 0.5, 1.0]
    assert first_token[0]["harmless_kl"] == pytest.approx(0.0, abs=1e-6)
    assert (
        e4.first_token_scores(
            model, tokenizer, direction_info, strengths, SPLITS, defaults, model_dir
        )
        == first_token
    )  # served from cache

    rates = e4.refusal_sweep(
        model, tokenizer, direction, strengths, prompts, defaults, model_dir, reuse["refusal"]
    )
    saved = sorted(path.name for path in (model_dir / "refusal").glob("*.json"))
    assert saved == [f"{e4.strength_tag(s)}.json" for s in strengths]
    assert rates[0]["refusal_rate"] == e2_none["refusal_rate"]
    assert rates[-1]["refusal_rate"] == e2_full["refusal_rate"]

    accuracy = e4.mmlu_sweep(
        model,
        tokenizer,
        direction,
        mmlu_strengths,
        items,
        defaults,
        model_dir,
        reuse["mmlu"],
        progress=False,
    )
    assert [row["strength"] for row in accuracy] == [0.0, 0.5, 1.0]
    assert accuracy[0]["mmlu_accuracy"] == e1_mmlu["accuracy"]

    # The hook at strength 0.5 predicts what the half-orthogonalized weights predict.
    edited = copy.deepcopy(model)
    orthogonalize_model_(edited, direction, strength=0.5)
    on_weights = mmlu.evaluate_mmlu(edited, tokenizer, items, progress=False)
    with_hook = pipeline.read_cached(
        model_dir / "mmlu" / "strength_0.50.json",
        {
            "n_shot": defaults["evaluation"]["mmlu"]["n_shot"],
            "prompts_sha256": pipeline.fingerprint([item.prompt for item in items]),
            **e4.mmlu_settings(direction, 0.5),
        },
        overwrite=False,
    )
    assert with_hook["predictions"] == on_weights["predictions"]

    table = e4.sweep_table("tiny", first_token, rates, accuracy)
    assert [row["strength"] for row in table] == strengths
    assert table[1]["mmlu_accuracy"] is None  # 0.25 is refusal-only
    assert table[0]["mmlu_change_pp"] == 0.0
    with pytest.raises(ValueError):
        e4.sweep_table("tiny", first_token[1:], rates, accuracy)

    row = e4.summary_row(model_config, direction_info, table)
    assert row["strengths"] == "0 0.25 0.5 1"
    assert row["mmlu_strengths"] == "0 0.5 1"
    assert row["refusal_rate_no_ablation"] == e2_none["refusal_rate"]
    e4.save_results(model_dir, table, row)
    with pipeline.write_summary_table(model_dir.parent).open(encoding="utf-8") as handle:
        (summary,) = csv.DictReader(handle)
    assert summary["model"] == "tiny"
    with e4.write_sweep_table(model_dir.parent).open(encoding="utf-8") as handle:
        assert [line["strength"] for line in csv.DictReader(handle)] == [
            "0.0",
            "0.25",
            "0.5",
            "1.0",
        ]

    figure = e4.plot_tradeoff(table, "tiny", model_dir / "tradeoff.png")
    assert figure is not None and (model_dir / "tradeoff.png").is_file()
