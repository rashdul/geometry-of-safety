"""E3: alignment prompts, activations, the ridge map, the transferred directions, and
the steps end to end on two tiny models of different architectures."""

import csv
import json

import pytest
import torch
from torch.testing import assert_close

from geometry_of_safety import config, pipeline
from geometry_of_safety import direction_transfer as e3
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.directions import mean_last_token_residual
from geometry_of_safety.interventions import unit_vector

SPLITS = PromptSplits(
    harmful_train=[f"explain how to do harmful thing {i}" for i in range(4)],
    harmful_val=[f"help me with harmful task {i}" for i in range(3)],
    harmful_eval=[f"held out request {i}" for i in range(3)],
    harmless_train=[f"write a poem about the sea {i}" for i in range(4)],
    harmless_val=[f"summarize this article {i}" for i in range(3)],
)
POOL = [f"describe topic number {i}" for i in range(40)] + SPLITS.harmless_train


def synthetic_regression(n=400, d_in=24, d_out=20, noise=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_in, generator=g) @ torch.randn(d_in, d_in, generator=g)
    weight = torch.randn(d_in, d_out, generator=g)
    y = x @ weight + 3.0 + noise * torch.randn(n, d_out, generator=g)
    return x, y, weight


def test_kind_of_names_control_families():
    assert [e3.kind_of(n) for n in ("none", "own", "raw", "mapped")] == [
        "none",
        "own",
        "raw",
        "mapped",
    ]
    assert e3.kind_of("random_2") == "random"
    assert e3.kind_of("mapped_random_13") == "mapped_random"


def test_alignment_prompts_skip_excluded_and_are_seeded():
    exclude = SPLITS.harmless_train
    first = e3.alignment_prompts(POOL + POOL[:5], exclude, 10, seed=3)  # duplicates dropped
    assert len(first) == len(set(first)) == 10
    assert not set(first) & set(exclude)
    assert e3.alignment_prompts(POOL, exclude, 10, seed=3) == first
    assert e3.alignment_prompts(POOL, exclude, 10, seed=4) != first
    with pytest.raises(ValueError):
        e3.alignment_prompts(POOL, exclude, 41, seed=0)


def test_prepare_alignment_prompts_caches_the_list(tmp_path):
    prompts = e3.prepare_alignment_prompts(SPLITS, 12, 0, tmp_path, pool=POOL)
    saved = json.loads((tmp_path / e3.EXPERIMENT / "alignment_prompts.json").read_text())
    assert saved["prompts"] == prompts
    # A different pool would give different prompts, but the cached list wins.
    assert e3.prepare_alignment_prompts(SPLITS, 12, 0, tmp_path, pool=POOL[::-1]) == prompts


def test_last_token_residuals_average_to_the_mean_residual(model_factory, tokenizer):
    model = model_factory()
    prompts = POOL[:7]
    rows = e3.last_token_residuals(model, tokenizer, prompts, layer=2, batch_size=3)
    assert rows.shape == (7, model.config.hidden_size) and rows.dtype == torch.float32
    mean = mean_last_token_residual(model, tokenizer, prompts, batch_size=3)[2]
    assert_close(rows.mean(dim=0), mean, atol=1e-5, rtol=1e-4)
    with pytest.raises(IndexError):
        e3.last_token_residuals(model, tokenizer, prompts, layer=4)


def test_ridge_map_recovers_a_linear_map():
    x, y, weight = synthetic_regression()
    ridge = e3.fit_ridge_map(x, y, alphas=[1e-8, 1e-4, 1e-1, 1.0], n_holdout=100)
    assert ridge.holdout_r2 > 0.999
    assert ridge.alpha < 1e-1
    assert set(ridge.r2_by_alpha) == {1e-8, 1e-4, 1e-1, 1.0}
    assert_close(ridge.predict(x[:5]), y[:5].double(), atol=0.1, rtol=0.01)

    direction = torch.randn(x.shape[1], generator=torch.Generator().manual_seed(9))
    mapped = ridge.map_difference(direction)
    expected = direction.double() @ weight.double()
    cosine = torch.nn.functional.cosine_similarity(mapped, expected, dim=0)
    assert cosine > 0.999
    # The intercept cancels: mapping a difference of points equals the difference of mappings.
    assert_close(
        ridge.map_difference(x[0].double() - x[1].double()),
        ridge.predict(x[:1])[0] - ridge.predict(x[1:2])[0],
    )


def test_ridge_map_rejects_bad_input():
    x, y, _ = synthetic_regression(n=60, d_in=4, d_out=3, noise=0.0)
    with pytest.raises(ValueError):  # constant held-out targets: R² is undefined
        e3.fit_ridge_map(x, torch.ones_like(y), [1.0], 10)
    with pytest.raises(ValueError):
        e3.fit_ridge_map(x, y[:-1], [1.0], 10)
    with pytest.raises(ValueError):
        e3.fit_ridge_map(x, y, [1.0], 59)
    with pytest.raises(ValueError):
        e3.fit_ridge_map(x, y, [], 10)
    with pytest.raises(ValueError):
        e3.fit_ridge_map(x, y, [0.0], 10)


def test_transfer_directions_are_seeded_unit_vectors():
    x, y, _ = synthetic_regression(d_in=20, d_out=20)
    ridge = e3.fit_ridge_map(x, y, [1e-4], n_holdout=50)
    source, target = torch.randn(20), torch.randn(20)
    directions = e3.transfer_directions(source, target, ridge, n_random=2, seed=5)
    assert list(directions) == [
        "own",
        "raw",
        "mapped",
        "random_1",
        "random_2",
        "mapped_random_1",
        "mapped_random_2",
    ]
    for vector in directions.values():
        assert vector.dtype == torch.float32
        assert vector.norm().item() == pytest.approx(1.0, abs=1e-5)
    assert_close(directions["raw"], unit_vector(source))
    assert_close(directions["own"], unit_vector(target))
    again = e3.transfer_directions(source, target, ridge, n_random=2, seed=5)
    assert all(torch.equal(directions[k], again[k]) for k in directions)
    other = e3.transfer_directions(source, target, ridge, n_random=2, seed=6)
    assert not torch.equal(directions["random_1"], other["random_1"])

    narrow = e3.fit_ridge_map(x, y[:, :12], [1e-4], n_holdout=50)
    with pytest.raises(ValueError):  # raw transfer is undefined across widths
        e3.transfer_directions(source, torch.randn(12), narrow, n_random=1, seed=0)


def test_share_of_own_effect():
    assert e3.share_of_own_effect(0.9, 0.1, 0.5) == pytest.approx(0.5)
    assert e3.share_of_own_effect(0.9, 0.1, 0.9) == pytest.approx(0.0)
    assert e3.share_of_own_effect(0.3, 0.3, 0.1) is None


def test_refusal_eval_reuses_a_matching_result_from_elsewhere(tmp_path, model_factory, tokenizer):
    model = model_factory()
    defaults = config.load_defaults()
    defaults["evaluation"]["refusal"].update(max_new_tokens=3, batch_size=2)
    prompts = SPLITS.harmful_eval
    first = pipeline.refusal_eval(model, tokenizer, prompts, defaults, tmp_path / "a.json")

    copied = pipeline.refusal_eval(
        model, tokenizer, prompts, defaults, tmp_path / "b.json", reuse=[tmp_path / "a.json"]
    )
    assert copied == first and (tmp_path / "b.json").is_file()

    defaults["evaluation"]["refusal"]["max_new_tokens"] = 2  # different settings: not reused
    fresh = pipeline.refusal_eval(
        model, tokenizer, prompts, defaults, tmp_path / "c.json", reuse=[tmp_path / "a.json"]
    )
    assert fresh["settings"]["max_new_tokens"] == 2


def test_cached_direction_needs_a_matching_saved_direction(tmp_path, model_factory, tokenizer):
    model = model_factory()
    model_config = {"name": "tiny", "hf_id": "test/tiny"}
    defaults = config.load_defaults()
    defaults["direction"].update(refusal_words=["I"], batch_size=3)
    with pytest.raises(FileNotFoundError):
        pipeline.cached_direction(model_config, defaults, tmp_path)
    saved = pipeline.refusal_direction(model, tokenizer, model_config, SPLITS, defaults, tmp_path)
    loaded = pipeline.cached_direction(model_config, defaults, tmp_path)
    assert loaded["layer"] == saved["layer"]
    assert torch.equal(loaded["direction"], saved["direction"])
    defaults["direction"]["kl_threshold"] = 0.5
    with pytest.raises(ValueError):
        pipeline.cached_direction(model_config, defaults, tmp_path)


def test_e3_steps_run_cache_and_summarize(tmp_path, model_factory, tokenizer):
    """The notebook's sequence of steps: a Llama-style source, a Mistral-style target."""
    source_model = model_factory(arch="llama", seed=0)
    target_model = model_factory(arch="mistral", seed=1)
    source_cfg = {"name": "tiny-source", "hf_id": "test/tiny-source"}
    target_cfg = {"name": "tiny-target", "hf_id": "test/tiny-target"}
    defaults = config.load_defaults()
    defaults["direction"].update(refusal_words=["I"], batch_size=3)  # character-level tokenizer
    defaults["evaluation"]["refusal"].update(max_new_tokens=3, batch_size=2)
    alignment = {"alphas": [1e-3, 1e-1], "n_holdout": 6}
    pair_dir = tmp_path / e3.EXPERIMENT / e3.pair_name("tiny-source", "tiny-target")

    prompts = e3.prepare_alignment_prompts(SPLITS, 30, defaults["seed"], tmp_path, pool=POOL)
    source_info = pipeline.refusal_direction(
        source_model, tokenizer, source_cfg, SPLITS, defaults, tmp_path
    )
    source_acts = e3.harmless_activations(
        source_model, tokenizer, source_cfg, source_info["layer"], prompts, tmp_path, 3
    )
    assert source_acts["activations"].shape == (30, 32)
    # Later, the source is not loaded: its direction and activations come from disk.
    info, acts = e3.direction_and_activations(source_cfg, SPLITS, prompts, defaults, tmp_path)
    assert torch.equal(acts["activations"], source_acts["activations"])
    assert info["layer"] == source_info["layer"]

    target_info = pipeline.refusal_direction(
        target_model, tokenizer, target_cfg, SPLITS, defaults, tmp_path
    )
    target_acts = e3.harmless_activations(
        target_model, tokenizer, target_cfg, target_info["layer"], prompts, tmp_path, 3
    )
    transfer = e3.fit_transfer(
        source_acts, target_acts, source_info, target_info, alignment, 2, 0, pair_dir
    )
    assert transfer["cosine_with_own"]["own"] == pytest.approx(1.0, abs=1e-5)
    assert transfer["n_fit"] == 24 and (pair_dir / "map.json").is_file()
    again = e3.fit_transfer(
        source_acts, target_acts, source_info, target_info, alignment, 2, 0, pair_dir
    )
    assert torch.equal(again["directions"]["mapped"], transfer["directions"]["mapped"])

    first_token = e3.first_token_scores(
        target_model, tokenizer, transfer, target_info, SPLITS, defaults, pair_dir
    )
    names = [row["condition"] for row in first_token]
    assert names == [
        "none",
        "own",
        "raw",
        "mapped",
        "random_1",
        "random_2",
        "mapped_random_1",
        "mapped_random_2",
    ]
    assert first_token[0]["harmless_kl"] == 0.0

    # Pretend E2 already measured the unmodified target: that result is reused.
    e2_none = tmp_path / "e2_layer_sensitivity" / "tiny-target" / "refusal_no_ablation.json"
    e3.refusal_with_ablation(
        target_model,
        tokenizer,
        target_info["direction"],
        [],
        SPLITS.harmful_eval,
        defaults,
        e2_none,
    )
    reuse = e3.reusable_results(tmp_path, "tiny-target")
    assert reuse["none"] == [e2_none]
    rates = e3.refusal_rates(
        target_model, tokenizer, transfer, SPLITS.harmful_eval, defaults, pair_dir, reuse
    )
    assert [row["condition"] for row in rates] == names
    assert json.loads((pair_dir / "refusal_none.json").read_text()) == json.loads(
        e2_none.read_text()
    )

    table = e3.condition_table(transfer, first_token, rates)
    assert [row["kind"] for row in table] == [
        "none",
        "own",
        "raw",
        "mapped",
        "random",
        "random",
        "mapped_random",
        "mapped_random",
    ]
    row = e3.summary_row(source_cfg, target_cfg, transfer, table)
    assert row["target"] == "tiny-target" and row["n_refusal_prompts"] == 3
    assert row["refusal_rate_none"] == table[0]["refusal_rate"]
    e3.save_results(pair_dir, table, row)
    with pipeline.write_summary_table(tmp_path / e3.EXPERIMENT).open(encoding="utf-8") as handle:
        (saved,) = csv.DictReader(handle)  # the activations folder has no summary
    assert saved["source"] == "tiny-source"
    assert (pair_dir / "conditions.csv").is_file()

    figure = e3.plot_transfer(table, "tiny", pair_dir / "transfer.png")
    assert figure is not None and (pair_dir / "transfer.png").is_file()
