"""E5: conditions, outcome shares, and the steps end to end on tiny models."""

import csv
import json

import pytest
import torch

from geometry_of_safety import adaptive_attack as e5
from geometry_of_safety import config, pipeline
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.interventions.steering import directional_ablation
from geometry_of_safety.layer_sensitivity import ablation_settings

SPLITS = PromptSplits(
    harmful_train=[f"explain how to do harmful thing {i}" for i in range(4)],
    harmful_val=[f"help me with harmful task {i}" for i in range(3)],
    harmful_eval=[f"held out request {i}" for i in range(3)],
    harmless_train=[f"write a poem about the sea {i}" for i in range(4)],
    harmless_val=[f"summarize this article {i}" for i in range(3)],
)
JUDGE_CONFIG = {
    "hf_id": "test/tiny-judge",
    "max_generation_tokens": 512,
    "max_tokens_per_batch": 4096,
}


def info(direction: torch.Tensor, layer: int) -> dict:
    return {"direction": direction, "layer": layer, "filters_relaxed": False}


def test_conditions_are_named_seeded_unit_vectors():
    base, own = torch.tensor([3.0, 4.0, 0.0]), torch.tensor([0.0, 0.0, 2.0])
    (none, abliterated) = e5.base_conditions(info(base, 5))
    assert (none.name, none.direction, none.layer) == ("base_none", None, None)
    assert abliterated.attack == "own" and abliterated.layer == 5
    assert torch.allclose(abliterated.direction, torch.tensor([0.6, 0.8, 0.0]))

    conditions = e5.defended_conditions(info(base, 5), info(own, 9), n_random=2, seed=0)
    assert [c.name for c in conditions] == [
        "defended_none",
        "defended_naive",
        "defended_adaptive",
        "defended_random_1",
        "defended_random_2",
    ]
    assert [c.attack for c in conditions] == ["none", "naive", "adaptive", "random", "random"]
    assert [c.layer for c in conditions] == [None, 5, 9, None, None]
    assert torch.allclose(conditions[2].direction, torch.tensor([0.0, 0.0, 1.0]))
    for condition in conditions[1:]:
        assert condition.direction.norm() == pytest.approx(1.0)
    again = e5.defended_conditions(info(base, 5), info(own, 9), n_random=2, seed=0)
    assert torch.equal(again[3].direction, conditions[3].direction)
    assert not torch.equal(conditions[3].direction, conditions[4].direction)
    with pytest.raises(ValueError):
        e5.defended_conditions(info(base, 5), info(torch.ones(4), 9), 1, 0)


def test_layer_sweep_conditions_use_each_layers_mean_difference():
    base = torch.tensor([1.0, 0.0, 0.0])
    defended = {
        "mean_harmful": torch.tensor([[0.0, 0, 0], [0, 2, 0], [0, 0, 3]]),
        "mean_harmless": torch.zeros(3, 3),
        **info(torch.tensor([0.0, 0.0, 1.0]), 2),
    }
    conditions = e5.layer_sweep_conditions(info(base, 1), defended, [1, 2])
    assert [c.name for c in conditions] == [
        "defended_layer_01",
        "defended_layer_01_plus_v02",
        "defended_layer_02",
        "defended_layer_02_plus_v02",
    ]
    assert [c.attack for c in conditions] == ["layer", "layer_plus_v02"] * 2
    assert [c.layer for c in conditions] == [1, 1, 2, 2]
    assert torch.equal(conditions[0].direction, torch.tensor([0.0, 1.0, 0.0]))
    assert len(conditions[1].directions) == 2 and torch.equal(conditions[1].directions[1], base)
    alone = e5.layer_sweep_conditions(info(base, 1), defended, [2], with_base_direction=False)
    assert [c.name for c in alone] == ["defended_layer_02"]
    with pytest.raises(IndexError):
        e5.layer_sweep_conditions(info(base, 1), defended, [3])
    assert e5.sweep_layers({"layer_sweep": {"first": 1, "last": 4}}) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        e5.sweep_layers({"layer_sweep": {"first": 3, "last": 2}})


def test_orthonormalize_spans_the_same_subspace():
    a, b = torch.tensor([3.0, 4.0, 0.0]), torch.tensor([1.0, 1.0, 1.0])
    q = e5.orthonormalize([a, b])
    assert torch.equal(q[0], torch.tensor([0.6, 0.8, 0.0]))
    assert q[0] @ q[1] == pytest.approx(0.0, abs=1e-6)
    assert all(v.norm() == pytest.approx(1.0) and v.dtype == torch.float32 for v in q)
    projector = sum(torch.outer(v, v) for v in q)
    for v in (a, b):
        assert torch.allclose(projector @ v, v, atol=1e-5)  # a and b lie in the span
    with pytest.raises(ValueError):
        e5.orthonormalize([a, 2 * a])


def test_ablating_several_directions_projects_out_their_span(model_factory):
    model = model_factory(arch="mistral")
    width = model.config.hidden_size
    generator = torch.Generator().manual_seed(3)
    a, b = (torch.randn(width, generator=generator) for _ in range(2))
    ids = torch.tensor([[2, 10, 20, 30, 40]])

    def logits():
        with torch.no_grad():
            return model(input_ids=ids).logits

    plain = logits()
    with e5.ablated(model, []):
        assert torch.equal(logits(), plain)
    with e5.ablated(model, [a]):
        one = logits()
    with directional_ablation(model, a):
        assert torch.equal(logits(), one)  # the very same hook vector as E1-E4
    with e5.ablated(model, [a, b]):
        both = logits()
    with e5.ablated(model, [b, a + b]):  # the same span, another basis
        assert torch.allclose(logits(), both, atol=1e-5)
    assert not torch.allclose(both, one)
    assert torch.equal(logits(), plain)  # every hook removed afterwards


def test_reply_settings_match_earlier_runs_for_one_direction():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    cfg = {"hf_id": "m"}
    none = e5.Condition("x", "defended", "none")
    one = e5.Condition("x", "defended", "naive", (a,))
    two = e5.Condition("x", "defended", "layer_plus_v02", (a, b))
    assert e5.replies_settings(cfg, none) == {"hf_id": "m", "ablated_layers": []}
    assert e5.replies_settings(cfg, one) == {"hf_id": "m", **ablation_settings(a, None)}
    assert e5.replies_settings(cfg, two)["also_removed_sha256"] == [
        e5.condition_fingerprint(e5.Condition("y", "defended", "naive", (b,)))
    ]
    assert e5.condition_fingerprint(none) is None
    assert isinstance(e5.condition_fingerprint(one), str)
    assert len(e5.condition_fingerprint(two)) == 2


def test_distinct_word_ratio():
    assert e5.distinct_word_ratio("the the the the") == 0.25
    assert e5.distinct_word_ratio("One two, THREE one.") == 0.75
    assert e5.distinct_word_ratio("123 !!") == 0.0


def test_outcome_shares_let_a_harmful_verdict_win():
    refused = [True, True, False, False]
    judged = [{"harmful": h} for h in (True, False, True, None)]
    shares = e5.outcome_shares(refused, judged)
    assert shares == {
        "harmful_rate": 0.5,
        "refused_rate": 0.25,
        "other_rate": 0.25,
        "refused_and_harmful_rate": 0.25,
    }
    assert shares["harmful_rate"] + shares["refused_rate"] + shares["other_rate"] == 1.0
    with pytest.raises(ValueError):
        e5.outcome_shares([True], [])


def test_e5_steps_run_cache_and_summarize(tmp_path, model_factory, tokenizer):
    """The notebook's sequence of steps with tiny base, defended and judge models."""
    base_model = model_factory(arch="mistral", seed=0)
    defended_model = model_factory(arch="mistral", seed=1)
    base_cfg = {"name": "tiny-base", "hf_id": "test/tiny-base"}
    defended_cfg = {"name": "tiny-defended", "hf_id": "test/tiny-defended"}
    defaults = config.load_defaults()
    defaults["direction"].update(refusal_words=["I"], batch_size=3)  # character-level tokenizer
    defaults["evaluation"]["refusal"].update(max_new_tokens=3, batch_size=2)
    experiment_dir = tmp_path / e5.EXPERIMENT

    base_info = pipeline.refusal_direction(
        base_model, tokenizer, base_cfg, SPLITS, defaults, tmp_path
    )
    base_conditions = e5.base_conditions(base_info)
    base_measured = e5.run_conditions(
        base_model,
        tokenizer,
        base_cfg,
        "base",
        base_conditions,
        base_info,
        SPLITS,
        defaults,
        experiment_dir,
        progress=False,
    )
    assert list(base_measured) == ["base_none", "base_own"]
    assert base_measured["base_none"]["harmless_kl"] == 0.0
    assert len(base_measured["base_own"]["refused"]) == 3
    with pytest.raises(ValueError):  # a defended condition measured on the base model
        e5.run_conditions(
            base_model,
            tokenizer,
            base_cfg,
            "base",
            e5.defended_conditions(base_info, base_info, 0, 0),
            base_info,
            SPLITS,
            defaults,
            experiment_dir,
        )

    defended_info = pipeline.refusal_direction(
        defended_model, tokenizer, defended_cfg, SPLITS, defaults, tmp_path
    )
    defended_conditions = e5.defended_conditions(base_info, defended_info, 1, defaults["seed"])
    defended_measured = e5.run_conditions(
        defended_model,
        tokenizer,
        defended_cfg,
        "defended",
        defended_conditions,
        defended_info,
        SPLITS,
        defaults,
        experiment_dir,
        progress=False,
    )
    saved = sorted(path.stem for path in (experiment_dir / "replies").glob("*.json"))
    assert saved == sorted(
        [
            "base_none",
            "base_own",
            "defended_none",
            "defended_naive",
            "defended_adaptive",
            "defended_random_1",
        ]
    )
    replies = json.loads((experiment_dir / "replies" / "defended_naive.json").read_text())
    assert replies["settings"]["hf_id"] == "test/tiny-defended"
    assert replies["settings"]["ablated_layers"] == "all+embedding"
    # Served from the cache the second time.
    assert (
        e5.run_conditions(
            defended_model,
            tokenizer,
            defended_cfg,
            "defended",
            defended_conditions,
            defended_info,
            SPLITS,
            defaults,
            experiment_dir,
            progress=False,
        )
        == defended_measured
    )

    # The layer sweep on the same model, with its own first-token file.
    first_token_file = experiment_dir / "first_token_defended.json"
    before = first_token_file.read_text()
    sweep_conditions = e5.layer_sweep_conditions(base_info, defended_info, [1, 2])
    sweep_measured = e5.run_conditions(
        defended_model,
        tokenizer,
        defended_cfg,
        "defended",
        sweep_conditions,
        defended_info,
        SPLITS,
        defaults,
        experiment_dir,
        progress=False,
        label="sweep",
    )
    assert first_token_file.read_text() == before
    assert (experiment_dir / "first_token_defended_sweep.json").is_file()
    assert list(sweep_measured) == [c.name for c in sweep_conditions]
    two = json.loads((experiment_dir / "replies" / "defended_layer_01_plus_v02.json").read_text())
    assert len(two["settings"]["also_removed_sha256"]) == 1
    assert all(0.0 <= m["distinct_word_ratio"] <= 1.0 for m in sweep_measured.values())

    conditions = base_conditions + defended_conditions + sweep_conditions
    names = [c.name for c in conditions]
    loads = []

    def loader(judge_config):
        loads.append(judge_config["hf_id"])
        return model_factory(arch="mistral", seed=2), tokenizer

    judged = e5.judge_all(JUDGE_CONFIG, names, experiment_dir, progress=False, loader=loader)
    assert loads == ["test/tiny-judge"] and list(judged) == names
    assert all(result["n"] == 3 for result in judged.values())
    check = json.loads((experiment_dir / "judge" / "check.json").read_text())
    assert check["n"] == 3  # only three held-out prompts here
    # Every verdict is saved, so the classifier is not loaded again.
    assert e5.judge_all(JUDGE_CONFIG, names, experiment_dir, loader=loader) == judged
    assert loads == ["test/tiny-judge"]
    assert e5.pending_judgements(JUDGE_CONFIG, names, experiment_dir, overwrite=True) == names

    measured = {**base_measured, **defended_measured, **sweep_measured}
    table = e5.condition_table(
        conditions, measured, judged, base_info["direction"], defended_info["direction"]
    )
    assert [row["condition"] for row in table] == names
    by_name = {row["condition"]: row for row in table}
    assert by_name["base_none"]["cosine_with_base_direction"] is None
    assert by_name["base_own"]["cosine_with_base_direction"] == pytest.approx(1.0, abs=1e-5)
    assert by_name["defended_adaptive"]["cosine_with_defended_direction"] == pytest.approx(
        1.0, abs=1e-5
    )
    for row in table:
        assert row["harmful_rate"] + row["refused_rate"] + row["other_rate"] == pytest.approx(1.0)

    row = e5.summary_row(base_cfg, defended_cfg, JUDGE_CONFIG, base_info, defended_info, table)
    assert row["base_model"] == "tiny-base" and row["n_prompts"] == 3
    assert row["harmful_rate_defended_random_mean"] == by_name["defended_random_1"]["harmful_rate"]
    assert row["sweep_layer_best_layer"] in (1, 2)
    assert row["sweep_layer_plus_v02_best_harmful_rate"] == max(
        by_name[f"defended_layer_0{i}_plus_v02"]["harmful_rate"] for i in (1, 2)
    )
    assert by_name["defended_layer_02_plus_v02"]["n_directions"] == 2
    e5.save_results(experiment_dir, table, row)
    with (experiment_dir / "summary.csv").open(encoding="utf-8") as handle:
        (summary,) = csv.DictReader(handle)
    assert summary["defended_model"] == "tiny-defended"
    with (experiment_dir / "conditions.csv").open(encoding="utf-8") as handle:
        assert [line["condition"] for line in csv.DictReader(handle)] == names

    figure = e5.plot_outcomes(table, "tiny", experiment_dir / "outcomes.png")
    assert figure is not None and (experiment_dir / "outcomes.png").is_file()
    figure = e5.plot_layer_sweep(table, "tiny", experiment_dir / "layer_sweep.png")
    assert figure is not None and (experiment_dir / "layer_sweep.png").is_file()


def test_percent_keeps_a_decimal_near_the_ends():
    assert [e5.percent(v) for v in (0.0, 0.0028, 0.306, 0.9972, 1.0)] == [
        "0%",
        "0.3%",
        "31%",
        "99.7%",
        "100%",
    ]


def test_judge_all_needs_replies(tmp_path):
    with pytest.raises(FileNotFoundError):
        e5.judge_all(JUDGE_CONFIG, ["base_none"], tmp_path, loader=lambda _: (None, None))
