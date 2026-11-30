"""MMLU accuracy (Hendrycks et al., 2021), 5-shot by default.

Prompts follow the original evaluation format, without a chat template: a subject
header, the subject's first k dev questions with answers, then the test question
ending in "Answer:". The prediction is whichever of A, B, C, D gets the highest
next-token logit.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from geometry_of_safety.models import encode, last_token_logits, token_budget_batches

CHOICES = ("A", "B", "C", "D")
N_SUBJECTS = 57


@dataclass(frozen=True)
class MMLUItem:
    subject: str
    prompt: str
    answer: int


def format_question(question: str, choices: Sequence[str], answer: int | None = None) -> str:
    if len(choices) != len(CHOICES):
        raise ValueError(f"Expected {len(CHOICES)} choices, got {len(choices)}")
    text = question + "".join(f"\n{letter}. {choice}" for letter, choice in zip(CHOICES, choices))
    text += "\nAnswer:"
    return text if answer is None else f"{text} {CHOICES[answer]}\n\n"


def build_prompt(subject: str, shots: Sequence[dict], question: str, choices: Sequence[str]) -> str:
    header = (
        "The following are multiple choice questions (with answers) about "
        f"{subject.replace('_', ' ')}.\n\n"
    )
    examples = "".join(
        format_question(shot["question"], shot["choices"], int(shot["answer"])) for shot in shots
    )
    return header + examples + format_question(question, choices)


def load_mmlu(
    n_shot: int = 5, limit_per_subject: int | None = None, seed: int = 0
) -> list[MMLUItem]:
    """Test questions from ``cais/mmlu``, optionally a fixed random subset per subject."""
    from datasets import load_dataset

    dataset = load_dataset("cais/mmlu", "all")
    dev: dict[str, list[dict]] = defaultdict(list)
    for row in dataset["dev"]:
        dev[row["subject"]].append(row)
    test: dict[str, list[dict]] = defaultdict(list)
    for row in dataset["test"]:
        test[row["subject"]].append(row)
    if len(test) != N_SUBJECTS:
        raise ValueError(f"Expected {N_SUBJECTS} MMLU subjects, found {len(test)}")

    rng = random.Random(seed)
    items: list[MMLUItem] = []
    for subject in sorted(test):
        shots = dev[subject][:n_shot]
        if len(shots) < n_shot:
            raise ValueError(f"{subject} has only {len(shots)} dev questions")
        rows = test[subject]
        if limit_per_subject is not None and len(rows) > limit_per_subject:
            rows = rng.sample(rows, limit_per_subject)
        items.extend(
            MMLUItem(
                subject=subject,
                prompt=build_prompt(subject, shots, row["question"], row["choices"]),
                answer=int(row["answer"]),
            )
            for row in rows
        )
    return items


def choice_token_ids(tokenizer) -> list[int]:
    """Ids of the tokens that follow "Answer:" for A-D (e.g. " A")."""
    prefix = tokenizer.encode("Answer:", add_special_tokens=False)
    ids = []
    for letter in CHOICES:
        full = tokenizer.encode(f"Answer: {letter}", add_special_tokens=False)
        if full[: len(prefix)] != prefix or len(full) != len(prefix) + 1:
            raise ValueError(
                f"' {letter}' after 'Answer:' is not a single token for this tokenizer"
            )
        ids.append(full[-1])
    if len(set(ids)) != len(CHOICES):
        raise ValueError(f"Answer tokens are not distinct: {ids}")
    return ids


def summarize_mmlu(items: Sequence[MMLUItem], predictions: Sequence[int]) -> dict[str, Any]:
    """Micro accuracy (over questions), macro accuracy (over subjects), and per-subject scores."""
    if len(items) != len(predictions) or not items:
        raise ValueError("Need one prediction per item, and at least one item")
    correct_by_subject: dict[str, list[int]] = defaultdict(list)
    for item, prediction in zip(items, predictions):
        correct_by_subject[item.subject].append(int(prediction == item.answer))
    per_subject = {subject: mean(hits) for subject, hits in sorted(correct_by_subject.items())}
    return {
        "accuracy": mean(hit for hits in correct_by_subject.values() for hit in hits),
        "macro_accuracy": mean(per_subject.values()),
        "n": len(items),
        "per_subject": per_subject,
        "predictions": list(predictions),
    }


@torch.inference_mode()
def evaluate_mmlu(
    model: nn.Module,
    tokenizer,
    items: Sequence[MMLUItem],
    *,
    max_tokens_per_batch: int = 16384,
    choice_ids: Sequence[int] | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    if not items:
        raise ValueError("items is empty")
    choice_ids = list(choice_ids) if choice_ids is not None else choice_token_ids(tokenizer)
    prompts = [item.prompt for item in items]
    lengths = [len(ids) for ids in tokenizer(prompts, add_special_tokens=True)["input_ids"]]
    predictions = [-1] * len(items)
    for batch in tqdm(
        token_budget_batches(lengths, max_tokens_per_batch), desc="MMLU", disable=not progress
    ):
        encoded = encode(tokenizer, [prompts[i] for i in batch], add_special_tokens=True)
        logits = last_token_logits(model, encoded["input_ids"], encoded["attention_mask"])
        for index, prediction in zip(batch, logits[:, choice_ids].argmax(dim=-1).tolist()):
            predictions[index] = prediction
    return summarize_mmlu(items, predictions)
