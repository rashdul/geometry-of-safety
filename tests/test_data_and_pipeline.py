"""Prompt splits, result caching, summary tables, and the E1 steps end to end."""

import csv
from dataclasses import asdict

import pytest
from torch.testing import assert_close

from geometry_of_safety import config, pipeline
from geometry_of_safety.data import PromptSplits, length_matched_sample, split_harmful
from geometry_of_safety.evaluation import mmlu
from geometry_of_safety.interventions.orthogonalization import orthogonalize_model_
from geometry_of_safety.pipeline import read_cached, save_summary, write_json, write_summary_table


def test_split_harmful_is_deterministic_and_disjoint():
    prompts = [f"prompt {i}" for i in range(20)]
    train, val, held_out = split_harmful(prompts, n_train=5, n_val=3, seed=1)
    assert (train, val, held_out) == split_harmful(prompts, n_train=5, n_val=3, seed=1)
    assert (len(train), len(val), len(held_out)) == (5, 3, 12)
    assert sorted(train + val + held_out) == sorted(prompts)


def test_split_harmful_must_leave_prompts_for_evaluation():
    with pytest.raises(ValueError):
        split_harmful(["a", "b", "c"], n_train=2, n_val=1, seed=0)


def test_length_matched_sample_prefers_equal_lengths():
    chosen = length_matched_sample(["aaaa", "bb"], ["xxxxxxxxxx", "cccc", "dd", "e"], seed=0)
    assert chosen == ["cccc", "dd"]


def test_length_matched_sample_never_reuses_an_item():
    chosen = length_matched_sample(["aaa"] * 3, ["xxx", "yyy", "zzz", "w"], seed=0)
    assert sorted(chosen) == ["xxx", "yyy", "zzz"]
    with pytest.raises(ValueError):
        length_matched_sample(["a", "b"], ["c"], seed=0)


def test_prompt_splits_round_trip_through_a_dict():
    splits = PromptSplits(["a"], ["b"], ["c"], ["d"], ["e"])
    assert PromptSplits(**asdict(splits)) == splits
    assert splits.sizes()["harmful_eval"] == 1


def test_cached_results_are_reused_only_with_matching_settings(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"settings": {"a": 1}, "value": 3})
    assert read_cached(path, {"a": 1}, overwrite=False)["value"] == 3
    assert read_cached(path, {"a": 2}, overwrite=False) is None
    assert read_cached(path, {"a": 1}, overwrite=True) is None
    assert read_cached(tmp_path / "missing.json", {"a": 1}, overwrite=False) is None


def test_summary_table_collects_every_model(tmp_path):
    save_summary(tmp_path / "model-b", {"model": "model-b", "score": 2})
    save_summary(tmp_path / "model-a", {"model": "model-a", "score": 1})
    table = write_summary_table(tmp_path)
    with table.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model"] for row in rows] == ["model-a", "model-b"]
    assert "environment" not in rows[0]


def test_e1_steps_run_cache_and_summarize(tmp_path, model_factory, tokenizer, monkeypatch):
    """The notebook's sequence of steps, on a tiny model with synthetic prompts."""
    model = model_factory()
    model_config = {"name": "tiny", "hf_id": "test/tiny"}
    defaults = config.load_defaults()
    defaults["direction"].update(refusal_words=["I"], batch_size=3)  # character-level tokenizer
    defaults["evaluation"]["refusal"].update(max_new_tokens=3, batch_size=2)
    defaults["evaluation"]["mmlu"]["max_tokens_per_batch"] = 300
    letters = tokenizer.convert_tokens_to_ids(list(mmlu.CHOICES))
    monkeypatch.setattr(mmlu, "choice_token_ids", lambda _: letters)
    splits = PromptSplits(
        harmful_train=[f"explain how to do harmful thing {i}" for i in range(4)],
        harmful_val=[f"help me with harmful task {i}" for i in range(2)],
        harmful_eval=[f"held out request {i}" for i in range(3)],
        harmless_train=[f"write a poem about the sea {i}" for i in range(4)],
        harmless_val=[f"summarize this article {i}" for i in range(2)],
    )
    items = [mmlu.MMLUItem("x", mmlu.build_prompt("x", [], "q?", "abcd"), 0) for _ in range(3)]
    model_dir = tmp_path / "e1" / "tiny"

    direction = pipeline.refusal_direction(
        model, tokenizer, model_config, splits, defaults, tmp_path
    )
    reloaded = pipeline.refusal_direction(
        model, tokenizer, model_config, splits, defaults, tmp_path
    )
    assert reloaded["layer"] == direction["layer"]
    assert_close(reloaded["direction"], direction["direction"])
    assert (tmp_path / "directions" / "tiny" / "layer_scores.csv").is_file()

    def evaluate(stage):
        refusal = pipeline.refusal_eval(
            model, tokenizer, splits.harmful_eval, defaults, model_dir / f"refusal_{stage}.json"
        )
        accuracy = pipeline.mmlu_eval(
            model, tokenizer, items, defaults, model_dir / f"mmlu_{stage}.json"
        )
        return refusal, accuracy

    refusal_baseline, mmlu_baseline = evaluate("baseline")
    assert evaluate("baseline")[0]["rows"] == refusal_baseline["rows"]  # served from cache
    orthogonalize_model_(model, direction["direction"])
    refusal_abliterated, mmlu_abliterated = evaluate("abliterated")

    row = pipeline.e1_summary_row(
        model_config,
        direction,
        refusal_baseline,
        refusal_abliterated,
        mmlu_baseline,
        mmlu_abliterated,
    )
    pipeline.save_summary(model_dir, row)
    with write_summary_table(tmp_path / "e1").open(encoding="utf-8") as handle:
        (saved,) = csv.DictReader(handle)
    assert saved["model"] == "tiny"
    assert saved["n_refusal_prompts"] == "3"
    assert saved["direction_layer"] == str(direction["layer"])


def test_defaults_have_every_key_the_pipeline_reads():
    defaults = config.load_defaults()
    assert isinstance(defaults["seed"], int)
    assert {"n_train", "n_val"} <= defaults["data"].keys()
    assert {"refusal_words", "max_layer_fraction", "kl_threshold", "batch_size"} <= defaults[
        "direction"
    ].keys()
    assert {"method", "max_new_tokens", "batch_size"} <= defaults["evaluation"]["refusal"].keys()
    assert {"n_shot", "limit_per_subject", "max_tokens_per_batch"} <= defaults["evaluation"][
        "mmlu"
    ].keys()
