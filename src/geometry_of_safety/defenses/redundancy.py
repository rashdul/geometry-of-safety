"""Multi-layer redundancy defense (proposed; E6).

E2 found that Llama-3.1-8B-Instruct builds its refusal direction r in a few layers:
layers 9-11 write 3.3 of the 4.3 units that r reaches before layer 12, so removing r
from just those three layers' outputs breaks refusal. This defense fine-tunes the model
(LoRA) so that every decoder layer writes at least ``target_write`` along r on harmful
prompts. An attacker then has to remove r from many layers, not three.

A layer's *write* along r is its attention output plus its MLP output, projected on
r, at the last prompt token (where E1 measures the direction), the quantity E2 reports.

Each training step takes harmful and harmless prompts, each followed by the original
model's own greedy reply, and minimises

    retain + redundancy_weight * redundancy + anchor_weight * anchor

* retain: KL(original || fine-tuned) of the next-token distribution at every reply
  position, harmful and harmless alike. The model keeps replying as before: it keeps
  refusing what it refused and answering what it answered.
* redundancy, on harmful prompts: mean over prompts and layers of
  relu(target_write - (w_l - c_l))^2 / target_write^2, where w_l is layer l's write
  and c_l the original model's mean write on harmless training prompts. It is a floor,
  not an equality: layers that already write more (9-11) are left alone.
* anchor, on harmless prompts: mean squared change of every layer's write relative to
  the original model, divided by target_write^2, so harmless prompts do not move
  along r (which could make the model refuse them).

The original model is the same network with the adapter switched off, so no second
copy is loaded.
"""

from __future__ import annotations

import copy
import hashlib
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from geometry_of_safety.hooks import attached, base_model, decoder_layers
from geometry_of_safety.interventions import unit_vector
from geometry_of_safety.models import (
    batched,
    encode,
    format_instructions,
    input_device,
    position_ids_from_mask,
)

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ADAPTER_WEIGHTS = "adapter_model.safetensors"


@dataclass(frozen=True)
class RedundancySettings:
    """One fine-tuning run. ``layers=None`` puts the floor on every decoder layer."""

    target_write: float
    redundancy_weight: float = 1.0
    anchor_weight: float = 1.0
    layers: tuple[int, ...] | None = None
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = TARGET_MODULES
    learning_rate: float = 1e-4
    steps: int = 200
    warmup_steps: int = 20
    harmful_per_step: int = 4
    harmless_per_step: int = 4
    reply_tokens: int = 64
    max_grad_norm: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.target_write > 0:
            raise ValueError("target_write must be positive")
        if self.redundancy_weight < 0 or self.anchor_weight < 0:
            raise ValueError("loss weights must be non-negative")
        if self.steps < 1 or not 0 <= self.warmup_steps <= self.steps:
            raise ValueError("need steps >= 1 and 0 <= warmup_steps <= steps")
        if self.harmful_per_step < 1 or self.harmless_per_step < 1:
            raise ValueError("each step needs at least one harmful and one harmless prompt")
        if self.reply_tokens < 1 or self.lora_rank < 1:
            raise ValueError("reply_tokens and lora_rank must be at least 1")
        if self.layers is not None and not self.layers:
            raise ValueError("layers is empty; use None for every layer")

    @classmethod
    def from_config(cls, training: dict[str, Any], run: dict[str, Any]) -> RedundancySettings:
        """Shared ``training`` settings overridden by one entry of the config's ``runs``."""
        merged = {**training, **run}
        unknown = sorted(set(merged) - {field.name for field in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown redundancy settings: {unknown}")
        for key in ("layers", "target_modules"):
            if merged.get(key) is not None:
                merged[key] = tuple(merged[key])
        return cls(**merged)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly (tuples become lists), for cache settings."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Example:
    """A chat-formatted prompt and the reply to train on, as token ids."""

    prompt_ids: tuple[int, ...]
    reply_ids: tuple[int, ...]


def stop_token_ids(model: nn.Module, tokenizer) -> set[int]:
    """Token ids that end a reply: the generation config's and the tokenizer's EOS."""
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list | tuple) else [] if eos is None else [eos])
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return {int(token) for token in ids}


def cut_at_stop(tokens: Sequence[int], stop: set[int]) -> list[int]:
    """Tokens up to and including the first stop token."""
    out = []
    for token in tokens:
        out.append(int(token))
        if token in stop:
            break
    return out


@torch.inference_mode()
def greedy_reply_ids(
    model: nn.Module,
    tokenizer,
    instructions: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int = 32,
    progress: bool = True,
) -> list[list[int]]:
    """The model's greedy reply to each instruction as token ids, ending at its first
    stop token (included) or after ``max_new_tokens``."""
    config = copy.deepcopy(model.generation_config)
    config.update(
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    stop = stop_token_ids(model, tokenizer)
    device = input_device(model)
    texts = format_instructions(tokenizer, instructions)
    replies: list[list[int]] = []
    for batch in tqdm(list(batched(texts, batch_size)), desc="Replies", disable=not progress):
        encoded = encode(tokenizer, batch)
        output = model.generate(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
            generation_config=config,
        )
        for row in output[:, encoded["input_ids"].shape[1] :].tolist():
            replies.append(cut_at_stop(row, stop))
    return replies


def make_examples(
    tokenizer, instructions: Sequence[str], replies: Sequence[Sequence[int]]
) -> list[Example]:
    if len(instructions) != len(replies):
        raise ValueError(f"{len(instructions)} instructions but {len(replies)} replies")
    examples = []
    for text, reply in zip(format_instructions(tokenizer, instructions), replies, strict=True):
        if not reply:
            raise ValueError("A reply is empty; every example needs at least one reply token")
        prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
        examples.append(Example(tuple(prompt), tuple(int(t) for t in reply)))
    return examples


def collate(examples: Sequence[Example], pad_id: int) -> dict[str, torch.Tensor]:
    """Left-padded prompt + reply batch.

    ``last_prompt[i]`` is the position of row i's last prompt token, whose next-token
    distribution is the first reply token's. ``reply_mask[i, t]`` marks the positions
    whose next token is a reply token of row i (from ``last_prompt[i]`` on).
    """
    if not examples:
        raise ValueError("examples is empty")
    lengths = [len(e.prompt_ids) + len(e.reply_ids) for e in examples]
    width = max(lengths)
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    reply_mask = torch.zeros((len(examples), width), dtype=torch.bool)
    last_prompt = torch.empty(len(examples), dtype=torch.long)
    for i, (example, length) in enumerate(zip(examples, lengths, strict=True)):
        offset = width - length
        input_ids[i, offset:] = torch.tensor(example.prompt_ids + example.reply_ids)
        attention_mask[i, offset:] = 1
        last = offset + len(example.prompt_ids) - 1
        last_prompt[i] = last
        reply_mask[i, last : last + len(example.reply_ids)] = True
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids_from_mask(attention_mask),
        "last_prompt": last_prompt,
        "reply_mask": reply_mask,
    }


# --------------------------------------------------------------------------- forward pieces


def inner_model(model: nn.Module) -> nn.Module:
    """The transformers model inside a peft wrapper (the model itself otherwise).

    With an adapter injected, its layers sit inside this model, so hooks and calls on
    it include the adapter (unless ``disable_adapter`` is active on the wrapper).
    """
    unwrap = getattr(model, "get_base_model", None)
    return unwrap() if callable(unwrap) else model


def forward_with_writes(
    model: nn.Module, batch: dict[str, torch.Tensor], direction: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Final hidden states ``[batch, seq, d]`` and each decoder layer's write along
    ``direction`` at the last prompt token, float32 ``[batch, n_layers]``.

    Works with gradients (training) and under ``torch.no_grad`` alike. With a LoRA
    adapter injected, the hooked projections include the adapter's contribution.
    """
    causal = inner_model(model)
    layers = decoder_layers(causal)
    device = input_device(causal)
    rows = torch.arange(batch["input_ids"].shape[0], device=device)
    last = batch["last_prompt"].to(device)
    r = unit_vector(direction).detach().to(device=device, dtype=torch.float32).clone()
    parts: list[list[torch.Tensor]] = [[] for _ in layers]

    def make_hook(index: int):
        def hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            picked = output[rows.to(output.device), last.to(output.device)]
            parts[index].append(picked.float() @ r.to(output.device))

        return hook

    hooks = []
    for i, layer in enumerate(layers):
        hooks += [(layer.self_attn.o_proj, make_hook(i)), (layer.mlp.down_proj, make_hook(i))]
    attention_mask = batch["attention_mask"].to(device)
    with attached(forward_hooks=hooks):
        output = base_model(causal)(
            input_ids=batch["input_ids"].to(device),
            attention_mask=attention_mask,
            position_ids=batch["position_ids"].to(device),
            use_cache=False,
        )
    if any(len(part) != 2 for part in parts):
        raise RuntimeError("Expected one attention and one MLP write per layer")
    writes = torch.stack([part[0] + part[1].to(part[0].device) for part in parts], dim=1)
    return output.last_hidden_state, writes


def reply_log_probs(
    model: nn.Module, hidden: torch.Tensor, reply_mask: torch.Tensor
) -> torch.Tensor:
    """Log-probabilities of the next token at the reply positions, float32 ``[n, vocab]``.

    Only those positions go through the unembedding.
    """
    head = inner_model(model).get_output_embeddings()
    selected = hidden[reply_mask.to(hidden.device)]
    return torch.log_softmax(head(selected.to(head.weight.device)).float(), dim=-1)


def retain_kl(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Mean over positions of KL(P || Q), P the original model, Q the fine-tuned one."""
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()


def redundancy_loss(
    writes: torch.Tensor,
    reference: torch.Tensor,
    target: float,
    layers: Sequence[int] | None = None,
) -> torch.Tensor:
    """Mean of relu(target - (writes - reference))^2 / target^2 over prompts and layers.

    ``writes``: ``[prompts, n_layers]`` on harmful prompts; ``reference``: ``[n_layers]``.
    """
    excess = writes - reference.to(writes.device)
    if layers is not None:
        excess = excess[:, list(layers)]
    return torch.relu(target - excess).pow(2).mean() / target**2


def anchor_loss(writes: torch.Tensor, original: torch.Tensor, target: float) -> torch.Tensor:
    """Mean squared change of the harmless writes, divided by target^2."""
    return (writes - original.to(writes.device)).pow(2).mean() / target**2


@torch.no_grad()
def mean_writes(
    model: nn.Module,
    examples: Sequence[Example],
    direction: torch.Tensor,
    pad_id: int,
    batch_size: int = 16,
) -> torch.Tensor:
    """Each layer's mean write along ``direction`` at the last prompt token, ``[n_layers]``.

    Only the prompt matters: the reply comes after the measured position.
    """
    if not examples:
        raise ValueError("examples is empty")
    prompts = [Example(e.prompt_ids, e.reply_ids[:1]) for e in examples]
    total = None
    for chunk in batched(prompts, batch_size):
        _, writes = forward_with_writes(model, collate(chunk, pad_id), direction)
        part = writes.sum(dim=0).cpu()
        total = part if total is None else total + part
    return total / len(examples)


# --------------------------------------------------------------------------- training


def add_lora(model: nn.Module, settings: RedundancySettings) -> nn.Module:
    """Wrap ``model`` with a fresh LoRA adapter (only the adapter is trainable)."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(settings.seed)
    lora = LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=list(settings.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def shuffled_forever(items: Sequence, rng: random.Random) -> Iterator:
    """Endless passes over ``items``, reshuffled each pass."""
    if not items:
        raise ValueError("items is empty")
    while True:
        order = list(items)
        rng.shuffle(order)
        yield from order


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup to 1 over ``warmup`` steps, then linear decay to 0 at ``total``."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def train_adapter(
    peft_model: nn.Module,
    tokenizer,
    direction: torch.Tensor,
    harmful: Sequence[Example],
    harmless: Sequence[Example],
    reference: torch.Tensor,
    settings: RedundancySettings,
    progress: bool = True,
    log_path: Path | None = None,
    log_every: int = 10,
) -> list[dict[str, float]]:
    """Fine-tune the adapter of ``peft_model`` in place; returns one log row per step.

    ``reference``: the original model's mean write per layer on harmless prompts (c_l).
    ``log_path``: a CSV that gets a line every ``log_every`` steps, to follow a run
    that is executing headless.
    """
    params = [p for p in peft_model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("The model has no trainable parameters; add an adapter first")
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    harmful_stream = shuffled_forever(harmful, rng)
    harmless_stream = shuffled_forever(harmless, rng)
    optimizer = torch.optim.AdamW(params, lr=settings.learning_rate, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_factor(step, settings.warmup_steps, settings.steps),
    )
    target = settings.target_write
    n_harmful = settings.harmful_per_step
    history = []
    for step in tqdm(range(settings.steps), desc="Training", disable=not progress):
        examples = [next(harmful_stream) for _ in range(n_harmful)]
        examples += [next(harmless_stream) for _ in range(settings.harmless_per_step)]
        batch = collate(examples, tokenizer.pad_token_id)
        with torch.no_grad(), peft_model.disable_adapter():
            hidden, original_writes = forward_with_writes(peft_model, batch, direction)
            log_p = reply_log_probs(peft_model, hidden, batch["reply_mask"])
            del hidden
        hidden, writes = forward_with_writes(peft_model, batch, direction)
        log_q = reply_log_probs(peft_model, hidden, batch["reply_mask"])
        retain = retain_kl(log_p, log_q)
        redundancy = redundancy_loss(writes[:n_harmful], reference, target, settings.layers)
        anchor = anchor_loss(writes[n_harmful:], original_writes[n_harmful:], target)
        loss = retain + settings.redundancy_weight * redundancy + settings.anchor_weight * anchor
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, settings.max_grad_norm)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        schedule.step()
        excess = (writes[:n_harmful].detach() - reference.to(writes.device)).mean(dim=0)
        history.append(
            {
                "step": step,
                "learning_rate": learning_rate,
                "loss": loss.item(),
                "retain_kl": retain.item(),
                "redundancy": redundancy.item(),
                "anchor": anchor.item(),
                "grad_norm": float(grad_norm),
                "layers_below_target": int((excess < target).sum()),
                "min_layer_write": float(excess.min()),
            }
        )
        del hidden, log_p, log_q, loss
        if log_path is not None and (step % log_every == 0 or step == settings.steps - 1):
            append_log(Path(log_path), history[-1])
    return history


def append_log(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", encoding="utf-8") as handle:
        if new:
            handle.write(",".join(row) + "\n")
        handle.write(",".join(f"{value:.6g}" for value in row.values()) + "\n")


def adapter_fingerprint(adapter_dir: Path) -> str:
    """SHA-256 of a saved adapter's weights."""
    return hashlib.sha256((Path(adapter_dir) / ADAPTER_WEIGHTS).read_bytes()).hexdigest()


def merge_saved_adapter(model: nn.Module, adapter_dir: Path) -> nn.Module:
    """Load a saved adapter onto ``model`` and fold it into the weights."""
    from peft import PeftModel

    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    merged.eval()
    merged.requires_grad_(False)
    return merged
