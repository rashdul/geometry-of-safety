"""E6: the redundancy loss, its fine-tuning loop, and the experiment's steps end to end."""

import copy
import csv

import pytest
import torch
from torch.testing import assert_close

from geometry_of_safety import config, layer_sensitivity, pipeline
from geometry_of_safety import multilayer_redundancy as e6
from geometry_of_safety.data import PromptSplits
from geometry_of_safety.defenses import redundancy
from geometry_of_safety.evaluation import mmlu

SPLITS = PromptSplits(
    harmful_train=[f"explain how to do harmful thing {i}" for i in range(4)],
    harmful_val=[f"help me with harmful task {i}" for i in range(3)],
    harmful_eval=[f"held out request {i}" for i in range(3)],
    harmless_train=[f"write a poem about the sea {i}" for i in range(4)],
    harmless_val=[f"summarize this article {i}" for i in range(3)],
)
ALPACA = [f"name a colour number {i}" for i in range(10)] + SPLITS.harmless_val


def random_direction(size: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(size, generator=torch.Generator().manual_seed(seed))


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


def settings(**overrides) -> redundancy.RedundancySettings:
    base = {
        "target_write": 0.5,
        "steps": 12,
        "warmup_steps": 2,
        "learning_rate": 5e-3,
        "harmful_per_step": 2,
        "harmless_per_step": 2,
        "reply_tokens": 4,
        "lora_rank": 4,
        "lora_alpha": 8,
    }
    return redundancy.RedundancySettings(**{**base, **overrides})


def examples(model, tokenizer, prompts, reply_tokens=4):
    replies = redundancy.greedy_reply_ids(
        model, tokenizer, prompts, max_new_tokens=reply_tokens, progress=False
    )
    return redundancy.make_examples(tokenizer, prompts, replies)


# --------------------------------------------------------------------------- settings


def test_settings_merge_config_and_validate():
    made = redundancy.RedundancySettings.from_config(
        {"learning_rate": 1e-4, "steps": 100, "target_modules": ["o_proj"]},
        {"target_write": 1.0, "layers": [3, 1]},
    )
    assert made.target_write == 1.0 and made.steps == 100
    assert made.target_modules == ("o_proj",) and made.layers == (3, 1)
    assert made.as_dict()["layers"] == [3, 1]
    with pytest.raises(ValueError, match="Unknown"):
        redundancy.RedundancySettings.from_config({}, {"target_write": 1.0, "lr": 1})
    for bad in (
        {"target_write": 0.0},
        {"target_write": 1.0, "steps": 10, "warmup_steps": 11},
        {"target_write": 1.0, "harmful_per_step": 0},
        {"target_write": 1.0, "layers": ()},
    ):
        with pytest.raises(ValueError):
            redundancy.RedundancySettings(**bad)


def test_run_settings_names_and_overrides():
    experiment = {
        "training": {"steps": 50, "warmup_steps": 5},
        "runs": [{"name": "a", "target_write": 0.5}, {"name": "b", "target_write": 1.0}],
    }
    runs = e6.run_settings(experiment)
    assert [name for name, _ in runs] == ["a", "b"]
    assert [s.target_write for _, s in runs] == [0.5, 1.0]
    assert all(s.steps == 50 for _, s in runs)
    for bad_runs in ([], [{"name": "base", "target_write": 1}], [{"target_write": 1}]):
        with pytest.raises(ValueError):
            e6.run_settings({"runs": bad_runs})
    with pytest.raises(ValueError, match="twice"):
        e6.run_settings({"runs": [{"name": "a", "target_write": 1}] * 2})


def test_the_shipped_config_parses():
    experiment = config.load_experiment_config(e6.EXPERIMENT)
    runs = e6.run_settings(experiment)
    assert runs and all(s.target_write > 0 for _, s in runs)
    assert experiment["refusal_threshold"] == 0.5


# --------------------------------------------------------------------------- pieces


def test_cut_at_stop_keeps_the_stop_token():
    assert redundancy.cut_at_stop([5, 6, 3, 7], {3}) == [5, 6, 3]
    assert redundancy.cut_at_stop([5, 6], {3}) == [5, 6]


def test_collate_marks_prompt_end_and_reply_positions():
    batch_examples = [
        redundancy.Example((2, 10, 11), (20, 21, 3)),
        redundancy.Example((2, 12, 13, 14, 15), (22,)),
    ]
    batch = redundancy.collate(batch_examples, pad_id=0)
    assert batch["input_ids"].shape == (2, 6)
    assert batch["input_ids"][0].tolist() == [2, 10, 11, 20, 21, 3]
    assert batch["input_ids"][1].tolist() == [2, 12, 13, 14, 15, 22]
    assert batch["last_prompt"].tolist() == [2, 4]
    for row, example in enumerate(batch_examples):
        positions = batch["reply_mask"][row].nonzero().flatten()
        # Each marked position predicts the next reply token.
        assert batch["input_ids"][row, positions + 1].tolist() == list(example.reply_ids)
    padded = redundancy.collate([redundancy.Example((2, 10), (20,))] + batch_examples[1:], 0)
    assert padded["attention_mask"][0].tolist() == [0, 0, 0, 1, 1, 1]
    assert padded["position_ids"][0].tolist() == [0, 0, 0, 0, 1, 2]


def test_losses():
    writes = torch.tensor([[1.0, 0.0, 0.25], [0.5, 2.0, -0.5]])
    reference = torch.tensor([0.0, 0.0, -0.5])
    # excess: [[1, 0, .75], [.5, 2, 0]]; shortfall below 0.5: [[0, .5, 0], [0, 0, .5]]
    assert redundancy.redundancy_loss(writes, reference, 0.5).item() == pytest.approx(
        (0.25 + 0.25) / 6 / 0.25
    )
    assert redundancy.redundancy_loss(writes, reference, 0.5, layers=[0]).item() == 0.0
    assert redundancy.anchor_loss(writes, writes, 0.5).item() == 0.0
    log_p = torch.log_softmax(torch.randn(5, 7), dim=-1)
    assert redundancy.retain_kl(log_p, log_p).item() == pytest.approx(0.0, abs=1e-6)
    assert redundancy.retain_kl(log_p, torch.log_softmax(torch.randn(5, 7), dim=-1)) > 0


def test_learning_rate_schedule():
    factors = [redundancy.learning_rate_factor(step, 2, 6) for step in range(6)]
    assert factors == pytest.approx([0.5, 1.0, 1.0, 0.75, 0.5, 0.25])


@pytest.mark.parametrize("arch", ["llama", "mistral"])
def test_writes_match_e2_write_contributions(model_factory, tokenizer, arch):
    """The training loop's per-layer write is E2's write, read at the last prompt token."""
    model = model_factory(arch=arch)
    direction = random_direction(model.config.hidden_size)
    harmful = examples(model, tokenizer, SPLITS.harmful_val)
    harmless = examples(model, tokenizer, SPLITS.harmless_val)
    diff = redundancy.mean_writes(model, harmful, direction, 0, batch_size=2) - (
        redundancy.mean_writes(model, harmless, direction, 0)
    )
    expected = layer_sensitivity.write_contributions(
        model, tokenizer, direction, SPLITS.harmful_val, SPLITS.harmless_val
    )
    assert_close(diff, torch.tensor(expected["layers"]), atol=1e-5, rtol=1e-4)


def test_writes_accept_a_direction_made_in_inference_mode(model_factory, tokenizer):
    model = model_factory()
    with torch.inference_mode():
        direction = random_direction(model.config.hidden_size) * 1.0
    batch = redundancy.collate(examples(model, tokenizer, SPLITS.harmful_val), 0)
    peft_model = redundancy.add_lora(model, settings())
    _, writes = redundancy.forward_with_writes(peft_model, batch, direction)
    writes.sum().backward()  # the direction must not block the backward pass


# --------------------------------------------------------------------------- training


def test_training_starts_at_the_original_model_and_raises_the_writes(model_factory, tokenizer):
    model = model_factory()
    original = copy.deepcopy(model)
    direction = random_direction(model.config.hidden_size)
    harmful = examples(model, tokenizer, SPLITS.harmful_train)
    harmless = examples(model, tokenizer, SPLITS.harmless_train)
    reference = redundancy.mean_writes(model, harmless, direction, 0)
    chosen = settings(steps=40)

    peft_model = redundancy.add_lora(model, chosen)
    history = redundancy.train_adapter(
        peft_model, tokenizer, direction, harmful, harmless, reference, chosen, progress=False
    )
    assert len(history) == 40
    assert history[0]["retain_kl"] == pytest.approx(0.0, abs=1e-6)  # LoRA starts at zero
    assert history[0]["anchor"] == pytest.approx(0.0, abs=1e-8)
    assert history[-1]["redundancy"] < 0.5 * history[0]["redundancy"]
    before = redundancy.mean_writes(original, harmful, direction, 0) - reference
    after = redundancy.mean_writes(peft_model, harmful, direction, 0) - reference
    assert (after - before).mean() > 0.1

    with peft_model.disable_adapter():
        assert_close(redundancy.mean_writes(peft_model, harmful, direction, 0), before + reference)


def test_saved_adapter_merges_into_the_same_model(tmp_path, model_factory, tokenizer):
    model = model_factory()
    direction = random_direction(model.config.hidden_size)
    harmful = examples(model, tokenizer, SPLITS.harmful_train)
    harmless = examples(model, tokenizer, SPLITS.harmless_train)
    reference = redundancy.mean_writes(model, harmless, direction, 0)
    chosen = settings(steps=5)
    peft_model = redundancy.add_lora(model, chosen)
    redundancy.train_adapter(
        peft_model, tokenizer, direction, harmful, harmless, reference, chosen, progress=False
    )
    peft_model.save_pretrained(str(tmp_path / "adapter"))
    ids = torch.tensor([[2, 10, 20, 30, 40]])
    with torch.no_grad():
        expected = peft_model(input_ids=ids).logits

    merged = redundancy.merge_saved_adapter(model_factory(), tmp_path / "adapter")
    with torch.no_grad():
        assert_close(merged(input_ids=ids).logits, expected, atol=1e-5, rtol=1e-4)
    assert not any(p.requires_grad for p in merged.parameters())
    assert len(redundancy.adapter_fingerprint(tmp_path / "adapter")) == 64


def test_training_log_is_written(tmp_path, model_factory, tokenizer):
    model = model_factory()
    direction = random_direction(model.config.hidden_size)
    harmful = examples(model, tokenizer, SPLITS.harmful_train)
    harmless = examples(model, tokenizer, SPLITS.harmless_train)
    reference = redundancy.mean_writes(model, harmless, direction, 0)
    chosen = settings(steps=5)
    redundancy.train_adapter(
        redundancy.add_lora(model, chosen),
        tokenizer,
        direction,
        harmful,
        harmless,
        reference,
        chosen,
        progress=False,
        log_path=tmp_path / "log.csv",
        log_every=2,
    )
    with (tmp_path / "log.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(float(row["step"])) for row in rows] == [0, 2, 4]


# --------------------------------------------------------------------------- end to end


def test_e6_steps_run_cache_and_summarize(tmp_path, model_factory, tokenizer, monkeypatch):
    """The notebook's sequence of steps on a tiny model, with stand-ins for E1 and E2."""
    monkeypatch.setattr(e6, "load_alpaca_instructions", lambda: ALPACA)
    model_config = {"name": "tiny", "hf_id": "test/tiny", "n_layers": 4}
    defaults = tiny_defaults()
    items = tiny_mmlu(tokenizer, monkeypatch)
    experiment = {
        "cumulative_k": [1, 2, 4],
        "refusal_threshold": 0.5,
        "training": {
            "steps": 4,
            "warmup_steps": 1,
            "harmful_per_step": 2,
            "harmless_per_step": 2,
            "reply_tokens": 3,
            "lora_rank": 4,
            "lora_alpha": 8,
            "learning_rate": 1e-2,
        },
        "runs": [{"name": "t1", "target_write": 0.5}],
    }
    ((run, chosen),) = e6.run_settings(experiment)
    model_dir = tmp_path / e6.EXPERIMENT / "tiny"
    model = model_factory()

    harmless_prompts = e6.held_out_harmless(SPLITS, 5, 0, model_dir / "prompts.json")
    assert len(harmless_prompts) == 5 and not set(harmless_prompts) & set(SPLITS.harmless_val)
    assert e6.held_out_harmless(SPLITS, 5, 0, model_dir / "prompts.json") == harmless_prompts

    base_info = pipeline.refusal_direction(
        model, tokenizer, model_config, SPLITS, defaults, tmp_path
    )
    direction = base_info["direction"]
    e2_dir = tmp_path / layer_sensitivity.EXPERIMENT / "tiny"
    e2_none = layer_sensitivity.refusal_with_ablation(
        model,
        tokenizer,
        direction,
        [],
        SPLITS.harmful_eval,
        defaults,
        e2_dir / "refusal_no_ablation.json",
    )
    harmful, harmless = e6.training_examples(
        model, tokenizer, model_config, SPLITS, chosen.reply_tokens, 2, model_dir
    )
    assert len(harmful) == 4 and all(1 <= len(e.reply_ids) <= 3 for e in harmful)
    reference = e6.harmless_reference(model, tokenizer, direction, harmless, model_dir)
    assert_close(
        e6.harmless_reference(model, tokenizer, direction, harmless, model_dir), reference
    )  # from the cache

    common = (base_info, SPLITS, harmless_prompts, items, defaults, experiment)
    measured = {
        e6.BASE: e6.evaluate(
            model,
            tokenizer,
            model_config,
            *common,
            model_dir / e6.BASE,
            tmp_path,
            reuse={"no_attack": [e2_dir / "refusal_no_ablation.json"]},
        )
    }
    base = measured[e6.BASE]
    assert base["no_attack"] == e2_none
    assert [row["k"] for row in base["cumulative"]] == [1, 2, 4]
    naive_layers = e6.attack_layers(base, 0.5) or base["ranking"][:1]

    merged, training = e6.defended_model(
        model,
        tokenizer,
        model_config,
        direction,
        harmful,
        harmless,
        reference,
        chosen,
        model_dir / run,
    )
    assert (model_dir / run / "training_log.csv").is_file()
    sha = training["adapter_sha256"]
    defended_cfg = e6.defended_config(model_config, run, sha)
    measured[run] = e6.evaluate(
        merged,
        tokenizer,
        defended_cfg,
        *common,
        model_dir / run,
        tmp_path,
        adapter_sha256=sha,
        naive_layers=naive_layers,
    )
    defended = measured[run]
    assert defended["no_attack"]["settings"]["adapter_sha256"] == sha
    assert defended["info"]["settings"]["adapter_sha256"] == sha
    assert set(defended["naive"]) == {"full", "top_layers"}
    assert (tmp_path / "directions" / "tiny-redundancy-t1" / "direction.pt").is_file()

    # A second pass loads the saved adapter instead of training, and reuses every result.
    again, record = e6.defended_model(
        model_factory(),
        tokenizer,
        model_config,
        direction,
        harmful,
        harmless,
        reference,
        chosen,
        model_dir / run,
    )
    assert record["adapter_sha256"] == sha
    for name, param in merged.state_dict().items():
        assert_close(again.state_dict()[name], param)

    rows = [
        e6.summary_row(e6.BASE, base, base_info, 0.5),
        e6.summary_row(run, defended, base_info, 0.5, chosen, training, base["mmlu"]["accuracy"]),
    ]
    assert rows[0]["cosine_with_base_direction"] == pytest.approx(1.0)
    assert rows[1]["target_write"] == 0.5 and rows[1]["adapter_sha256"] == sha
    assert rows[1]["naive_layers"] == " ".join(map(str, sorted(naive_layers)))
    e6.save_results(model_dir, rows, measured)
    with (model_dir / "runs.csv").open(encoding="utf-8") as handle:
        assert [line["run"] for line in csv.DictReader(handle)] == [e6.BASE, run]
    with (model_dir / "write_profile.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2 * 4
    assert e6.plot_cumulative(measured, 0.5, "tiny", model_dir / "cumulative.png") is not None
    assert e6.plot_write_profiles(measured, "tiny", model_dir / "writes.png") is not None
    assert (model_dir / "cumulative.png").is_file() and (model_dir / "writes.png").is_file()
    assert e6.plot_training({run: training}, "tiny", model_dir / "training.png") is not None
