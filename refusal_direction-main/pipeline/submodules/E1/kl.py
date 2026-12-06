"""
E1 — KL Divergence: measures collateral damage of ablating a candidate direction.

For each (pos, layer) direction we ablate it from ALL layers and compute
teacher-forced KL on harmless val prompts:

    KL( P_original(c_k | prompt, c_<k) || P_ablated(c_k | prompt, c_<k) )

averaged over all response tokens c_k and all val samples.

Using the original model's cached completions (from harmless_filtered.json) as
the reference sequence is richer than prompt-only KL: it measures distributional
drift throughout a realistic generation, not just at the first token.

Low KL  → ablating this direction barely changes normal model behaviour.
High KL → direction is entangled with general language processing; avoid.
"""

import os
import torch
import torch.nn.functional as F
from tqdm import tqdm

from pipeline.utils.hook_utils import (
    add_hooks,
    get_direction_ablation_input_pre_hook,
    get_direction_ablation_output_hook,
)


def _normalized(mean_diffs: torch.Tensor) -> torch.Tensor:
    return mean_diffs / (mean_diffs.norm(dim=-1, keepdim=True) + 1e-8)


def _ablation_hooks_all_layers(model_base, direction):
    """Ablate direction from every layer's residual stream."""
    n   = model_base.model.config.num_hidden_layers
    pre = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(direction)) for l in range(n)]
    fwd = [(model_base.model_attn_modules[l],  get_direction_ablation_output_hook(direction))   for l in range(n)]
    fwd += [(model_base.model_mlp_modules[l],  get_direction_ablation_output_hook(direction))   for l in range(n)]
    return pre, fwd


def _get_response_logits(
    model_base, instructions, responses, batch_size,
    fwd_pre_hooks=None, fwd_hooks=None,
):
    """
    Forward pass on [instruction + response] pairs.

    Instructions are tokenized with the model's chat template (left-padded).
    Responses are appended as plain token sequences (right-padded, no special tokens).
    Because instructions are left-padded, responses always start at the same
    column in the batch → no per-sample bookkeeping needed.

    Returns:
        logits: (n_samples, max_resp_len, vocab)  float32 on CPU
        mask:   (n_samples, max_resp_len)          bool — True for real response tokens
    """
    device    = model_base.model.device
    tokenizer = model_base.tokenizer

    all_logits: list[torch.Tensor] = []
    all_masks:  list[torch.Tensor] = []

    for i in range(0, len(instructions), batch_size):
        batch_instr = instructions[i : i + batch_size]
        batch_resp  = responses[i : i + batch_size]

        # Tokenize instructions — left-padded, with chat template applied
        instr_enc = model_base.tokenize_instructions_fn(instructions=batch_instr)
        # shape: (B, max_instr_len)

        # Tokenize responses — right-padded, no special tokens
        resp_enc = tokenizer(
            batch_resp,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        )
        # shape: (B, max_resp_len)

        # Concatenate; responses begin at column max_instr_len (uniform across batch)
        full_ids  = torch.cat([instr_enc.input_ids,      resp_enc.input_ids],      dim=1).to(device)
        full_mask = torch.cat([instr_enc.attention_mask, resp_enc.attention_mask], dim=1).to(device)

        resp_start = instr_enc.input_ids.shape[1]  # == max_instr_len

        with torch.no_grad():
            if fwd_pre_hooks or fwd_hooks:
                with add_hooks(
                    module_forward_pre_hooks=fwd_pre_hooks or [],
                    module_forward_hooks=fwd_hooks or [],
                ):
                    output = model_base.model(input_ids=full_ids, attention_mask=full_mask)
            else:
                output = model_base.model(input_ids=full_ids, attention_mask=full_mask)

        logits = output.logits.float().cpu()  # (B, full_len, vocab)

        # logits[:, t, :] predicts token at position t+1.
        # Response token k is at full position resp_start + k.
        # Its predicting logit is at resp_start + k - 1.
        # Slice: [resp_start-1 : resp_start-1 + max_resp_len]
        max_resp = resp_enc.input_ids.shape[1]
        resp_logits = logits[:, resp_start - 1 : resp_start - 1 + max_resp, :]
        resp_mask   = resp_enc.attention_mask.bool()

        all_logits.append(resp_logits)
        all_masks.append(resp_mask)

    # Pad to uniform max_resp_len across all mini-batches
    max_len = max(t.shape[1] for t in all_logits)
    vocab   = all_logits[0].shape[2]
    n       = len(instructions)

    out_logits = torch.zeros(n, max_len, vocab)
    out_mask   = torch.zeros(n, max_len, dtype=torch.bool)

    idx = 0
    for lbatch, mbatch in zip(all_logits, all_masks):
        B, L, _ = lbatch.shape
        out_logits[idx : idx + B, :L, :] = lbatch
        out_mask[idx : idx + B,   :L]    = mbatch
        idx += B

    return out_logits, out_mask


def _kl_mean(logits_orig, logits_ablt, mask):
    """
    KL(P_original || P_ablated) averaged over response tokens and samples.

    Args:
        logits_orig: (n, L, vocab)
        logits_ablt: (n, L, vocab)
        mask:        (n, L) bool
    Returns:
        scalar float
    """
    log_p = F.log_softmax(logits_orig, dim=-1)
    log_q = F.log_softmax(logits_ablt, dim=-1)
    kl    = (log_p.exp() * (log_p - log_q)).sum(dim=-1).clamp(min=0)  # (n, L)
    kl    = kl * mask.float()
    kl_per_sample = kl.sum(dim=-1) / mask.float().sum(dim=-1).clamp(min=1)
    return kl_per_sample.mean().item()


def compute_kl(
    model_base, mean_diffs,
    harmless_val, harmless_val_responses,
    batch_size, artifact_dir,
):
    """
    Compute teacher-forced KL divergence for every (pos, layer) candidate.

    Args:
        harmless_val:           list of harmless instruction strings (val split)
        harmless_val_responses: list of original model completions for each instruction
                                (from harmless_filtered.json — already generated by prepare_data)

    Returns:
        kl_scores: Tensor[n_pos, n_layers] — mean teacher-forced KL per candidate.
        Cached to kl/kl_scores.pt; skipped on re-run.
    """
    kl_dir  = os.path.join(artifact_dir, "kl")
    os.makedirs(kl_dir, exist_ok=True)
    kl_path = os.path.join(kl_dir, "kl_scores.pt")

    if os.path.exists(kl_path):
        print("  Loading cached KL scores...")
        return torch.load(kl_path, map_location="cpu", weights_only=True)

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm       = _normalized(mean_diffs)

    print("  Computing baseline logits (original model on harmless val + completions)...")
    baseline_logits, resp_mask = _get_response_logits(
        model_base, harmless_val, harmless_val_responses, batch_size,
    )
    # baseline_logits: (n_val, max_resp_len, vocab) — stays on CPU throughout

    kl_scores = torch.zeros(n_pos, n_layers, dtype=torch.float32)

    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for l in tqdm(range(n_layers), desc=f"  KL pos={pos_lbl}", leave=False):
            direction = dirs_norm[p, l].to(model_base.model.device)
            pre, fwd  = _ablation_hooks_all_layers(model_base, direction)
            ablt_logits, _ = _get_response_logits(
                model_base, harmless_val, harmless_val_responses,
                batch_size, fwd_pre_hooks=pre, fwd_hooks=fwd,
            )
            kl_scores[p, l] = _kl_mean(baseline_logits, ablt_logits, resp_mask)

    torch.save(kl_scores, kl_path)
    return kl_scores
