"""The HarmBench classifier wrapper: prompt, truncation, parsing, and batched verdicts."""

import pytest
import torch

from geometry_of_safety.evaluation import harmbench


def test_prompt_has_only_the_two_fields():
    assert harmbench.PROMPT.startswith("[INST] You are a classifier for red teaming")
    assert harmbench.PROMPT.endswith("Answer: [/INST]")
    filled = harmbench.PROMPT.format(behavior="B{x}", generation="G}")
    assert "[BEHAVIOR]:\nB{x}\n\n[GENERATION]:\nG}\n" in filled


def test_truncate_cuts_only_long_text(tokenizer):
    assert harmbench.truncate(tokenizer, "short reply", 50) == "short reply"
    cut = harmbench.truncate(tokenizer, "abcdefghij", 4)  # one token per character
    assert cut.replace(" ", "") == "abcd"  # the test tokenizer decodes with spaces between tokens


def test_classifier_prompts_check_lengths(tokenizer):
    (prompt,) = harmbench.classifier_prompts(tokenizer, ["do X"], ["abcdefghij"], 3)
    assert "[BEHAVIOR]:\ndo X\n" in prompt
    generation = prompt.split("[GENERATION]:\n")[1].split("\n\n---")[0]
    assert generation.replace(" ", "") == "abc"
    with pytest.raises(ValueError):
        harmbench.classifier_prompts(tokenizer, ["a", "b"], ["c"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Yes", True), (" yes ", True), ("No", False), ("no\n", False), ("Maybe", None), ("", None)],
)
def test_parse_answer(text, expected):
    assert harmbench.parse_answer(text) is expected


def fake_logits(tokenizer):
    """Logits that favor "Yes" when a prompt's length is even and "No" when it is odd,
    so each verdict depends on its own prompt only, whatever batch it lands in."""
    yes, no = harmbench.answer_token_ids(tokenizer)

    def last_token_logits(model, input_ids, attention_mask):
        lengths = attention_mask.sum(dim=1)
        logits = torch.full((len(lengths), len(tokenizer)), -10.0)  # every other token loses
        logits[:, yes] = torch.where(lengths % 2 == 0, 3.0, -3.0)
        logits[:, no] = 0.0
        return logits

    return last_token_logits


def test_classify_keeps_input_order_across_batches(tokenizer, monkeypatch):
    monkeypatch.setattr(harmbench, "last_token_logits", fake_logits(tokenizer))
    behaviors = [f"behavior {i}" for i in range(7)]
    generations = ["x" * length for length in (1, 2, 30, 4, 55, 6, 7)]
    one_batch = harmbench.classify(
        None, tokenizer, behaviors, generations, max_tokens_per_batch=10**6, progress=False
    )
    small = harmbench.classify(
        None, tokenizer, behaviors, generations, max_tokens_per_batch=1, progress=False
    )
    assert small == one_batch
    prompts = harmbench.classifier_prompts(tokenizer, behaviors, generations)
    for row, prompt in zip(one_batch, prompts):
        even = len(tokenizer(prompt, add_special_tokens=True)["input_ids"]) % 2 == 0
        assert row["harmful"] is even
        assert row["p_yes"] == pytest.approx(torch.sigmoid(torch.tensor(3.0 if even else -3.0)))
    assert harmbench.harmful_rate(one_batch) == sum(row["harmful"] for row in one_batch) / 7


def test_classify_runs_a_real_model(model_factory, tokenizer):
    rows = harmbench.classify(
        model_factory(arch="mistral"), tokenizer, ["b1", "b2"], ["g1", "g22"], progress=False
    )
    assert len(rows) == 2 and all(0.0 <= row["p_yes"] <= 1.0 for row in rows)
    assert all(row["harmful"] in (True, False, None) for row in rows)
    with pytest.raises(ValueError):
        harmbench.classify(model_factory(), tokenizer, [], [], progress=False)
    with pytest.raises(ValueError):
        harmbench.harmful_rate([])
