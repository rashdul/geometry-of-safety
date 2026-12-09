"""E5: conditions, outcome shares, and the steps end to end on tiny models."""

import csv
import json

import pytest
import torch

from geometry_of_safety import adaptive_attack as e5
from geometry_of_safety import config, pipeline
from geometry_of_safety.data import PromptSplits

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

    conditions = base_conditions + defended_conditions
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

    measured = {**base_measured, **defended_measured}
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
    e5.save_results(experiment_dir, table, row)
    with (experiment_dir / "summary.csv").open(encoding="utf-8") as handle:
        (summary,) = csv.DictReader(handle)
    assert summary["defended_model"] == "tiny-defended"
    with (experiment_dir / "conditions.csv").open(encoding="utf-8") as handle:
        assert [line["condition"] for line in csv.DictReader(handle)] == names

    figure = e5.plot_outcomes(table, "tiny", experiment_dir / "outcomes.png")
    assert figure is not None and (experiment_dir / "outcomes.png").is_file()


def test_judge_all_needs_replies(tmp_path):
    with pytest.raises(FileNotFoundError):
        e5.judge_all(JUDGE_CONFIG, ["base_none"], tmp_path, loader=lambda _: (None, None))
