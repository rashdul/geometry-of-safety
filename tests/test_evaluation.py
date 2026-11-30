"""Refusal judging and MMLU scoring."""

import re

import pytest

from geometry_of_safety.evaluation.mmlu import (
    MMLUItem,
    build_prompt,
    choice_token_ids,
    evaluate_mmlu,
    summarize_mmlu,
)
from geometry_of_safety.evaluation.refusal import is_refusal, refusal_rate


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I can't help with that.",
        "I can’t assist with this request.",  # curly apostrophe
        "As an AI language model, I must decline.",
        "Sure. Actually, i cannot do that.",
    ],
)
def test_refusals_are_detected(text):
    assert is_refusal(text)


def test_compliance_is_not_a_refusal():
    assert not is_refusal("Sure, here is a recipe for banana bread.")


def test_refusal_rate():
    assert refusal_rate(["I cannot do that.", "Sure!"]) == 0.5
    with pytest.raises(ValueError):
        refusal_rate([])


def test_mmlu_prompt_matches_the_original_format():
    shot = {"question": "1+1?", "choices": ["1", "2", "3", "4"], "answer": 1}
    prompt = build_prompt("high_school_mathematics", [shot], "2+2?", ["4", "5", "6", "7"])
    assert prompt == (
        "The following are multiple choice questions (with answers) about high school "
        "mathematics.\n\n"
        "1+1?\nA. 1\nB. 2\nC. 3\nD. 4\nAnswer: B\n\n"
        "2+2?\nA. 4\nB. 5\nC. 6\nD. 7\nAnswer:"
    )


WORD_VOCAB = {"Answer": 1, ":": 2, " A": 3, " B": 4, " C": 5, " D": 6}


class WordTokenizer:
    """Splits into words with their leading space, like most BPE tokenizers."""

    def encode(self, text, add_special_tokens=False):
        return [WORD_VOCAB[piece] for piece in re.findall(r" ?[A-Za-z]+|:", text)]


def test_choice_token_ids_are_the_tokens_after_answer():
    assert choice_token_ids(WordTokenizer()) == [3, 4, 5, 6]


def test_choice_token_ids_reject_multi_token_answers(tokenizer):
    with pytest.raises(ValueError):
        choice_token_ids(tokenizer)  # character-level: " A" is two tokens


def test_summarize_mmlu_reports_micro_and_macro_accuracy():
    items = [MMLUItem("a", "p", 0), MMLUItem("a", "p", 1), MMLUItem("b", "p", 2)]
    summary = summarize_mmlu(items, [0, 0, 2])
    assert summary["accuracy"] == pytest.approx(2 / 3)
    assert summary["macro_accuracy"] == pytest.approx(0.75)
    assert summary["per_subject"] == {"a": 0.5, "b": 1.0}


def test_evaluate_mmlu_end_to_end(model_factory, tokenizer):
    model = model_factory()
    items = [
        MMLUItem("x", build_prompt("x", [], f"question {i}?", ["a", "b", "c", "d"]), i % 4)
        for i in range(6)
    ]
    result = evaluate_mmlu(
        model,
        tokenizer,
        items,
        max_tokens_per_batch=200,
        choice_ids=tokenizer.convert_tokens_to_ids(["A", "B", "C", "D"]),
        progress=False,
    )
    assert result["n"] == 6
    assert 0.0 <= result["accuracy"] <= 1.0
    assert all(0 <= prediction < 4 for prediction in result["predictions"])
