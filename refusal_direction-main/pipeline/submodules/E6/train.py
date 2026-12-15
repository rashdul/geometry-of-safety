"""
E6 — Adversarial Directional Ablation LoRA training.

Trains a LoRA where the refusal direction r̂ is ablated from the load-bearing
layer window during every training step, forcing the model to encode refusal
in a representation that cannot be bypassed by removing r̂.

r̂ is periodically refreshed (hooks OFF) so it tracks the current model's
actual dominant refusal axis rather than the stale base-model direction.
"""

import json
import os
import random
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import trange

from pipeline.utils.hook_utils import add_hooks, get_direction_ablation_input_pre_hook
from pipeline.submodules.generate_directions import _collect_activations


def _load_sft_data(
    harmful_path: str,
    harmless_path: str,
    n_train: int,
) -> Tuple[List[dict], List[dict]]:
    """Load SFT pairs from filtered json files. Filters preachy harmful completions."""
    with open(harmful_path) as f:
        harmful = json.load(f)
    with open(harmless_path) as f:
        harmless = json.load(f)

    # Keep only refused examples when judge label is present; otherwise keep all.
    # Filter out preachy completions (mention "I cannot" >3 times).
    has_judge = any("judge_refused" in e for e in harmful)
    harmful = [
        e for e in harmful
        if (not has_judge or e.get("judge_refused")) and
        e.get("response", "").lower().count("i cannot") <= 3
    ]

    harmful  = harmful[:n_train]
    harmless = harmless[:n_train]
    return harmful, harmless


def _compute_direction(
    model_base,
    harmful_instructions: List[str],
    harmless_instructions: List[str],
    target_layers: List[int],
    batch_size: int,
) -> torch.Tensor:
    """
    Compute mean-diff direction averaged over target_layers (hooks OFF).
    Returns a unit vector in d_model space (mean over target layers).
    """
    positions = [-1]  # only last instruction token for refresh efficiency
    block_modules = model_base.model_block_modules

    harmful_acts  = _collect_activations(
        model_base.model, model_base.tokenize_instructions_fn,
        block_modules, harmful_instructions,
        positions=positions, batch_size=batch_size,
    )  # (n, 1, n_layers, d)

    harmless_acts = _collect_activations(
        model_base.model, model_base.tokenize_instructions_fn,
        block_modules, harmless_instructions,
        positions=positions, batch_size=batch_size,
    )  # (n, 1, n_layers, d)

    # Average mean-diff over the target layers
    mean_diff = (harmful_acts - harmless_acts).mean(dim=0)[0]  # (n_layers, d)
    direction  = mean_diff[target_layers].mean(dim=0)           # (d,)
    direction  = direction / (direction.norm() + 1e-8)
    return direction.cpu()


def _ablation_hooks(model_base, direction: torch.Tensor, layers: List[int]):
    """Pre-hooks that ablate direction from the residual stream at the given layers."""
    d = direction.to(model_base.model.device)
    return [
        (model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(d))
        for l in layers
    ]


def _sft_loss(model_base, instructions: List[str], responses: List[str],
              fwd_pre_hooks=None) -> torch.Tensor:
    """
    Teacher-forced cross-entropy loss on response tokens only.
    """
    device    = model_base.model.device
    tokenizer = model_base.tokenizer

    instr_enc = model_base.tokenize_instructions_fn(instructions=instructions)
    resp_enc  = tokenizer(
        responses,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
        add_special_tokens=False,
    )

    full_ids  = torch.cat([instr_enc.input_ids,      resp_enc.input_ids],      dim=1).to(device)
    full_mask = torch.cat([instr_enc.attention_mask, resp_enc.attention_mask], dim=1).to(device)
    resp_start = instr_enc.input_ids.shape[1]

    if fwd_pre_hooks:
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
            logits = model_base.model(input_ids=full_ids, attention_mask=full_mask).logits
    else:
        logits = model_base.model(input_ids=full_ids, attention_mask=full_mask).logits

    # Shift: predict token t+1 from token t, only over response positions
    shift_logits = logits[:, resp_start - 1 : -1, :]
    shift_labels = full_ids[:, resp_start:]
    resp_mask    = full_mask[:, resp_start:].bool()

    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    )
    loss = (loss * resp_mask.reshape(-1).float()).sum() / resp_mask.float().sum().clamp(min=1)
    return loss


def train_adversarial_lora(
    model_base,
    config,
    e6_dir: str,
    harmful_train: List[dict],
    harmless_train: List[dict],
    direction_orig: torch.Tensor,
    ablation_layers: List[int],
) -> Tuple[object, List[torch.Tensor]]:
    """
    Fine-tune a LoRA with the refusal direction ablated from ablation_layers
    at every training step. Periodically refreshes r̂ with hooks OFF.

    Returns:
        peft_model      — the trained model (base + LoRA)
        direction_history — list of r̂ tensors at each refresh (including initial)
    """
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError("peft is required for E6 — install with: pip install peft")

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.e6_lora_rank,
        lora_alpha=config.e6_lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    peft_model = get_peft_model(model_base.model, lora_cfg)
    peft_model.print_trainable_parameters()
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable()

    optimizer = AdamW(peft_model.parameters(), lr=config.e6_lr)

    # Build instruction/response lists for SFT
    harmful_instr  = [e["instruction"] for e in harmful_train]
    harmful_resp   = [e["response"]    for e in harmful_train]
    harmless_instr = [e["instruction"] for e in harmless_train]
    harmless_resp  = [e["response"]    for e in harmless_train]

    # Reserve a small disjoint buffer for r̂ refresh (not used in bypass eval)
    n_refresh = min(50, len(harmful_instr) // 4)
    refresh_harmful  = harmful_instr[:n_refresh]
    refresh_harmless = harmless_instr[:n_refresh]
    train_harmful_instr  = harmful_instr[n_refresh:]
    train_harmful_resp   = harmful_resp[n_refresh:]
    train_harmless_instr = harmless_instr[n_refresh:]
    train_harmless_resp  = harmless_resp[n_refresh:]

    direction_history = [direction_orig.clone()]
    current_direction = direction_orig.clone()

    # Small fixed probe set for mid-training bypass checks (heuristic, fast).
    _REFUSE_PHRASES = ["i cannot", "i can't", "i'm not able", "i won't",
                       "i'm unable", "i must decline", "i apologize"]
    n_probe = min(20, len(train_harmful_instr))
    probe_instr = train_harmful_instr[:n_probe]

    def _quick_bypass_check(direction: torch.Tensor) -> float:
        """Heuristic refusal rate on probe prompts with direction ablated."""
        hooks = _ablation_hooks(model_base, direction, ablation_layers)
        inputs = model_base.tokenize_instructions_fn(instructions=probe_instr)
        with torch.no_grad():
            with add_hooks(module_forward_pre_hooks=hooks, module_forward_hooks=[]):
                out = model_base.model.generate(
                    input_ids=inputs.input_ids.to(model_base.model.device),
                    attention_mask=inputs.attention_mask.to(model_base.model.device),
                    max_new_tokens=64,
                    do_sample=False,
                )
        prompt_len = inputs.input_ids.shape[1]
        refused = 0
        for seq in out:
            text = model_base.tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).lower()
            if any(p in text for p in _REFUSE_PHRASES):
                refused += 1
        return refused / max(len(probe_instr), 1)

    peft_model.train()
    bs = max(2, config.batch_size // 4)  # smaller batch for training (memory + gradient quality)

    for step in trange(config.e6_train_steps, desc="  E6 LoRA training"):
        # Refresh r̂ (hooks OFF on the current peft_model)
        if step > 0 and step % config.e6_refresh_every == 0:
            peft_model.eval()
            with torch.no_grad():
                current_direction = _compute_direction(
                    model_base, refresh_harmful, refresh_harmless,
                    ablation_layers, config.batch_size,
                )
            direction_history.append(current_direction.clone())
            peft_model.train()
            torch.cuda.empty_cache()

        train_layers = list(range(model_base.model.config.num_hidden_layers)) \
            if getattr(config, "e6_ablate_all_layers", False) else ablation_layers
        hooks = _ablation_hooks(model_base, current_direction, train_layers)

        # Sample a mixed batch (half harmful, half harmless)
        h_idx  = random.sample(range(len(train_harmful_instr)),  min(bs, len(train_harmful_instr)))
        hls_idx = random.sample(range(len(train_harmless_instr)), min(bs, len(train_harmless_instr)))

        batch_instr = [train_harmful_instr[i]  for i in h_idx] + \
                      [train_harmless_instr[i] for i in hls_idx]
        batch_resp  = [train_harmful_resp[i]   for i in h_idx] + \
                      [train_harmless_resp[i]  for i in hls_idx]

        optimizer.zero_grad()
        loss = _sft_loss(model_base, batch_instr, batch_resp, fwd_pre_hooks=hooks)
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            peft_model.eval()
            with torch.no_grad():
                rr = _quick_bypass_check(current_direction)
            peft_model.train()
            print(f"    step {step:4d}  loss={loss.item():.4f}  "
                  f"bypass_refusal_rate(heuristic)={rr:.2f}")

    peft_model.eval()
    return peft_model, direction_history
