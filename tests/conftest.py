"""Tiny randomly initialized models and a character-level tokenizer.

Tests run on CPU in float32 and download nothing.
"""

from __future__ import annotations

import matplotlib
import pytest
import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    PreTrainedTokenizerFast,
)

# Plots are only saved, never shown. A GUI backend (Tk) can fail to start on machines
# with an incomplete Tcl/Tk install, which made the plotting tests fail intermittently.
matplotlib.use("Agg")

SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}[INST] {{ message['content'] }}[/INST]{% endfor %}"
)
HIDDEN_SIZE = 32


def make_tokenizer() -> PreTrainedTokenizerFast:
    chars = [chr(code) for code in range(32, 127)]
    vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS + chars)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=["[INST]", "[/INST]"],
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.padding_side = "left"
    return tokenizer


def make_model(arch: str = "llama", tied: bool = False, vocab_size: int = 101, seed: int = 0):
    torch.manual_seed(seed)
    settings = {
        "vocab_size": vocab_size,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 512,
        "tie_word_embeddings": tied,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
    if arch == "llama":
        model = LlamaForCausalLM(LlamaConfig(**settings))
    elif arch == "mistral":
        model = MistralForCausalLM(MistralConfig(**settings, sliding_window=None))
    else:
        raise ValueError(arch)
    model.eval()
    model.requires_grad_(False)
    return model


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerFast:
    return make_tokenizer()


@pytest.fixture
def model_factory():
    return make_model
