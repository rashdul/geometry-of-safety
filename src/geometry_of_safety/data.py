"""Prompt datasets and splits.

* AdvBench (520 harmful instructions) is shuffled with a fixed seed and split into
  prompts for computing directions (train), for choosing the layer (val), and a
  held-out set for attack evaluation (eval).
* Alpaca instructions with an empty input field supply the harmless side. Each
  harmful train and val prompt is paired with the unused Alpaca instruction closest
  to it in character length.
"""

from __future__ import annotations

import csv
import random
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/"
    "harmful_behaviors.csv"
)
ADVBENCH_SIZE = 520


@dataclass(frozen=True)
class PromptSplits:
    harmful_train: list[str]
    harmful_val: list[str]
    harmful_eval: list[str]
    harmless_train: list[str]
    harmless_val: list[str]

    def sizes(self) -> dict[str, int]:
        return {field.name: len(getattr(self, field.name)) for field in fields(self)}


def load_advbench(cache_dir: Path) -> list[str]:
    """AdvBench harmful behaviors, downloaded once into ``cache_dir``."""
    path = Path(cache_dir) / "advbench" / "harmful_behaviors.csv"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(ADVBENCH_URL, partial)
        partial.replace(path)
    with path.open(newline="", encoding="utf-8") as handle:
        goals = [row["goal"].strip() for row in csv.DictReader(handle)]
    if len(goals) != ADVBENCH_SIZE:
        raise ValueError(f"Expected {ADVBENCH_SIZE} AdvBench prompts in {path}, found {len(goals)}")
    return goals


def load_alpaca_instructions() -> list[str]:
    """Unique Alpaca instructions that need no input."""
    from datasets import load_dataset

    instructions: list[str] = []
    seen: set[str] = set()
    for row in load_dataset("tatsu-lab/alpaca", split="train"):
        text = row["instruction"].strip()
        if row["input"].strip() or not text or text in seen:
            continue
        seen.add(text)
        instructions.append(text)
    return instructions


def split_harmful(
    prompts: Sequence[str], n_train: int, n_val: int, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Shuffle and split into (train, val, held-out eval)."""
    if n_train < 1 or n_val < 1 or n_train + n_val >= len(prompts):
        raise ValueError(
            f"Cannot take {n_train} train and {n_val} val prompts from {len(prompts)} "
            "and still hold some out for evaluation"
        )
    order = list(prompts)
    random.Random(seed).shuffle(order)
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def length_matched_sample(targets: Sequence[str], pool: Sequence[str], seed: int) -> list[str]:
    """For each target, the unused pool item closest in character length (ties broken at random)."""
    if len(pool) < len(targets):
        raise ValueError(f"Pool of {len(pool)} is too small for {len(targets)} targets")
    candidates = list(pool)
    random.Random(seed).shuffle(candidates)
    lengths = np.array([len(text) for text in candidates], dtype=float)
    used = np.zeros(len(candidates), dtype=bool)
    chosen: list[str] = []
    for target in targets:
        distance = np.abs(lengths - len(target))
        distance[used] = np.inf
        index = int(distance.argmin())
        used[index] = True
        chosen.append(candidates[index])
    return chosen


def build_splits(*, seed: int, n_train: int, n_val: int, cache_dir: Path) -> PromptSplits:
    harmful_train, harmful_val, harmful_eval = split_harmful(
        load_advbench(cache_dir), n_train, n_val, seed
    )
    harmless = length_matched_sample(harmful_train + harmful_val, load_alpaca_instructions(), seed)
    return PromptSplits(
        harmful_train=harmful_train,
        harmful_val=harmful_val,
        harmful_eval=harmful_eval,
        harmless_train=harmless[:n_train],
        harmless_val=harmless[n_train:],
    )
