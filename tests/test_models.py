"""Batching, padding, and forward-pass helpers."""

import pytest
import torch
from torch.testing import assert_close

from geometry_of_safety import models
from geometry_of_safety.models import (
    encode,
    format_instructions,
    generate_completions,
    last_token_logits,
    position_ids_from_mask,
    token_budget_batches,
)


def test_token_budget_batches_cover_every_index_within_budget():
    lengths = [5, 50, 7, 30, 30, 2, 120]
    batches = token_budget_batches(lengths, max_tokens=64)
    assert sorted(index for batch in batches for index in batch) == list(range(len(lengths)))
    for batch in batches:
        assert len(batch) == 1 or max(lengths[i] for i in batch) * len(batch) <= 64


def test_position_ids_ignore_left_padding():
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    assert position_ids_from_mask(mask).tolist() == [[0, 0, 0, 1], [0, 1, 2, 3]]


def test_chat_formatting_and_left_padding(tokenizer):
    texts = format_instructions(tokenizer, ["hi", "hello there"])
    assert texts[0] == "<s>[INST] hi[/INST]"
    encoded = encode(tokenizer, texts)
    assert encoded["attention_mask"][0, 0] == 0
    assert encoded["input_ids"][0, -1] == encoded["input_ids"][1, -1]


def test_last_token_logits_match_an_unpadded_forward_pass(model_factory, tokenizer):
    model = model_factory()
    encoded = encode(tokenizer, format_instructions(tokenizer, ["hi", "hello there"]))
    batched_logits = last_token_logits(model, encoded["input_ids"], encoded["attention_mask"])
    for i in range(2):
        ids = encoded["input_ids"][i][encoded["attention_mask"][i].bool()].unsqueeze(0)
        with torch.no_grad():
            expected = model(input_ids=ids).logits[0, -1]
        assert_close(batched_logits[i], expected, atol=1e-5, rtol=1e-4)


def test_generate_completions_returns_one_string_per_prompt(model_factory, tokenizer):
    model = model_factory()
    completions = generate_completions(
        model,
        tokenizer,
        ["hi", "hello there", "x"],
        max_new_tokens=3,
        batch_size=2,
        progress=False,
    )
    assert len(completions) == 3
    assert all(isinstance(text, str) for text in completions)


def fake_gpu_load(monkeypatch, model_factory, tokenizer, device_map):
    """Make load_model "load" a tiny model placed as ``device_map`` says, with CUDA present."""

    def from_pretrained(hf_id, **kwargs):
        model = model_factory()
        model.hf_device_map = device_map
        return model

    monkeypatch.setattr(models.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    monkeypatch.setattr(models, "load_tokenizer", lambda hf_id: tokenizer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return {"hf_id": "test/tiny", "dtype": "float32", "n_layers": 4, "d_model": 32}


def test_load_model_refuses_a_model_partly_offloaded_to_cpu(monkeypatch, model_factory, tokenizer):
    placement = {"model.layers.0": 0, "lm_head": "cpu"}
    config = fake_gpu_load(monkeypatch, model_factory, tokenizer, placement)
    with pytest.raises(RuntimeError, match="does not fit in GPU memory.*offloaded to cpu"):
        models.load_model(config)


def test_load_model_accepts_a_model_entirely_on_the_gpu(monkeypatch, model_factory, tokenizer):
    config = fake_gpu_load(monkeypatch, model_factory, tokenizer, {"": 0})
    model, loaded_tokenizer = models.load_model(config)
    assert loaded_tokenizer is tokenizer
    assert not model.training
