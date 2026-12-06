"""Model and tokenizer loading, chat formatting, and batched forward passes.

Tokenizers are left-padded so that position -1 is always the last real token.
"""

from __future__ import annotations

import copy
import gc
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from geometry_of_safety.hooks import base_model

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a config dtype name to torch, falling back to float16 on GPUs without bfloat16."""
    if name not in DTYPES:
        raise ValueError(f"Unknown dtype {name!r}; expected one of {sorted(DTYPES)}")
    dtype = DTYPES[name]
    if (
        dtype is torch.bfloat16
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] < 8
    ):
        warnings.warn(
            "This GPU has no native bfloat16 support; loading in float16 instead.", stacklevel=2
        )
        return torch.float16
    return dtype


def load_tokenizer(hf_id: str):
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_config: dict[str, Any], device_map: str | dict = "auto"):
    """Load the model and tokenizer described by a configs/models/*.yaml mapping."""
    hf_id = model_config["hf_id"]
    tokenizer = load_tokenizer(hf_id)
    # use_kernels=False: transformers 5 otherwise swaps in Hugging Face Hub kernels for
    # RMSNorm and rotary embeddings whenever the `kernels` package is installed, which
    # changes numerics between environments and needs a download at load time.
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=resolve_dtype(model_config["dtype"]),
        device_map=device_map,
        use_kernels=False,
    )
    model.eval()
    model.requires_grad_(False)

    # With too little GPU memory, device_map="auto" quietly moves layers to the CPU or
    # disk. The hooks and forward helpers here assume every weight is on the GPU, so an
    # offloaded model fails later with an obscure "meta tensor" error. Stop here instead.
    placements = {str(device) for device in (getattr(model, "hf_device_map", None) or {}).values()}
    offloaded = sorted(placements & {"cpu", "disk"})
    if offloaded and torch.cuda.is_available():
        del model
        release_memory()
        raise RuntimeError(
            f"{hf_id} does not fit in GPU memory: part of it was offloaded to "
            f"{' and '.join(offloaded)}. Use a GPU with at least 20 GB, such as an L4 or A100."
        )

    expected = {
        "num_hidden_layers": model_config["n_layers"],
        "hidden_size": model_config["d_model"],
    }
    actual = {key: getattr(model.config, key) for key in expected}
    if actual != expected:
        raise ValueError(f"{hf_id}: config says {expected}, model has {actual}")
    return model, tokenizer


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def input_device(model: nn.Module) -> torch.device:
    return model.get_input_embeddings().weight.device


def batched(items: Sequence, batch_size: int) -> Iterator[list]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def token_budget_batches(lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Group indices, longest first, so that each padded batch holds at most ``max_tokens``.

    A sequence longer than ``max_tokens`` gets a batch of its own.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    current: list[int] = []
    for index in order:
        # Longest first, so the batch's first member sets its padded length.
        if current and lengths[current[0]] * (len(current) + 1) > max_tokens:
            batches.append(current)
            current = []
        current.append(index)
    if current:
        batches.append(current)
    return batches


def format_instructions(tokenizer, instructions: Sequence[str]) -> list[str]:
    """Wrap each instruction as a single user turn, ending where the assistant reply begins."""
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        for text in instructions
    ]


def encode(tokenizer, texts: Sequence[str], add_special_tokens: bool = False):
    """Tokenize with left padding. Chat-formatted text already contains BOS, hence the default."""
    return tokenizer(
        list(texts), return_tensors="pt", padding=True, add_special_tokens=add_special_tokens
    )


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)


@torch.inference_mode()
def forward_last_hidden(
    model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Run the decoder stack and return the final-norm hidden state at the last position."""
    device = input_device(model)
    attention_mask = attention_mask.to(device)
    output = base_model(model)(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask,
        position_ids=position_ids_from_mask(attention_mask),
        use_cache=False,
    )
    return output.last_hidden_state[:, -1]


@torch.inference_mode()
def last_token_logits(
    model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Next-token logits at the final position, as float32 ``[batch, vocab]``.

    Only the last position goes through the unembedding, so long MMLU prompts never
    materialize ``[batch, seq, vocab]`` logits.
    """
    if getattr(model.config, "final_logit_softcapping", None):
        raise NotImplementedError(
            "Models with final logit softcapping (e.g. Gemma 2) are not supported"
        )
    hidden = forward_last_hidden(model, input_ids, attention_mask)
    head = model.get_output_embeddings()
    return head(hidden.to(head.weight.device)).float()


@torch.inference_mode()
def generate_completions(
    model: nn.Module,
    tokenizer,
    instructions: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int = 32,
    progress: bool = True,
) -> list[str]:
    """Greedy completions to chat-formatted instructions, without the prompt."""
    texts = format_instructions(tokenizer, instructions)
    config = copy.deepcopy(model.generation_config)
    config.update(
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    device = input_device(model)
    completions: list[str] = []
    for batch in tqdm(list(batched(texts, batch_size)), desc="Generating", disable=not progress):
        encoded = encode(tokenizer, batch)
        output = model.generate(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
            generation_config=config,
        )
        new_tokens = output[:, encoded["input_ids"].shape[1] :]
        completions.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return completions
