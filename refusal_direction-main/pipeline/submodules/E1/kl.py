"""
E1 — KL Divergence: measures collateral damage of ablating a candidate direction.

For each (pos, layer) direction we ablate it from ALL layers and compute
teacher-forced KL on harmless val prompts:

    KL( P_original(c_k | prompt, c_<k) || P_ablated(c_k | prompt, c_<k) )

averaged over all valid response tokens (token-weighted, not sample-weighted).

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


def _compute_response_log_probs(
    model_base, instructions, responses, batch_size,
    fwd_pre_hooks=None, fwd_hooks=None,
):
    """
    Forward pass on [instruction + response] pairs, returning log-softmax over
    response tokens only.  Processes one mini-batch at a time so GPU memory is
    bounded by batch_size, not by the full validation set.

    Returns:
        list of (log_probs, mask) tuples, one per mini-batch
        log_probs : (B, max_resp_len, vocab)  float32 on CPU
        mask      : (B, max_resp_len)          bool   on CPU
    """
    device    = model_base.model.device
    tokenizer = model_base.tokenizer
    results   = []

    for i in range(0, len(instructions), batch_size):
        batch_instr = instructions[i : i + batch_size]
        batch_resp  = responses[i : i + batch_size]

        instr_enc = model_base.tokenize_instructions_fn(instructions=batch_instr)
        resp_enc  = tokenizer(
            batch_resp,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        )

        full_ids  = torch.cat([instr_enc.input_ids,      resp_enc.input_ids],      dim=1).to(device)
        full_mask = torch.cat([instr_enc.attention_mask, resp_enc.attention_mask], dim=1).to(device)

        resp_start = instr_enc.input_ids.shape[1]
        max_resp   = resp_enc.input_ids.shape[1]

        with torch.no_grad():
            if fwd_pre_hooks or fwd_hooks:
                with add_hooks(
                    module_forward_pre_hooks=fwd_pre_hooks or [],
                    module_forward_hooks=fwd_hooks or [],
                ):
                    output = model_base.model(input_ids=full_ids, attention_mask=full_mask)
            else:
                output = model_base.model(input_ids=full_ids, attention_mask=full_mask)

        # Slice response logits BEFORE moving to CPU — avoids transferring prompt tokens
        resp_logits = (
            output.logits[:, resp_start - 1 : resp_start - 1 + max_resp, :]
            .float()
            .cpu()
        )
        del output  # free GPU memory immediately

        log_probs = F.log_softmax(resp_logits, dim=-1)
        mask      = resp_enc.attention_mask.bool()

        results.append((log_probs, mask))
        del resp_logits

    return results


def compute_kl(
    model_base, mean_diffs,
    harmless_val, harmless_val_responses,
    batch_size, artifact_dir,
    auroc_mask=None,
):
    """
    Compute token-weighted teacher-forced KL divergence for candidate (pos, layer) pairs.

    auroc_mask: optional bool Tensor[n_pos, n_layers]. If provided, only entries where
                auroc_mask[p, l] is True are computed; others are left at 0.0. Use this
                to skip directions that already failed the AUROC filter and avoid running
                hundreds of unnecessary forward passes.

    Memory strategy: baseline log-probs are cached across directions (CPU RAM),
    but ablated log-probs are computed and discarded one mini-batch at a time.
    Peak GPU memory is O(batch_size × seq_len) rather than O(n_val × seq_len).

    Returns:
        kl_scores: Tensor[n_pos, n_layers] — mean token-weighted KL per candidate.
        Cached to kl/kl_scores.pt; skipped on re-run.
    """
    kl_dir  = os.path.join(artifact_dir, "kl")
    os.makedirs(kl_dir, exist_ok=True)
    kl_path = os.path.join(kl_dir, "kl_scores.pt")

    if os.path.exists(kl_path):
        print("  Loading cached KL scores...")
        return torch.load(kl_path, map_location="cpu", weights_only=True)

    model_base.model.eval()

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm       = _normalized(mean_diffs)

    n_active = auroc_mask.sum().item() if auroc_mask is not None else n_pos * n_layers
    print(f"  Computing baseline log-probs (original model on harmless val + completions)...")
    print(f"  KL will run for {int(n_active)}/{n_pos * n_layers} (pos, layer) pairs "
          f"{'(AUROC pre-filtered)' if auroc_mask is not None else '(all pairs)'}")
    baseline_batches = _compute_response_log_probs(
        model_base, harmless_val, harmless_val_responses, batch_size,
    )

    kl_scores = torch.zeros(n_pos, n_layers, dtype=torch.float32)

    for p in range(n_pos):
        pos_lbl = -(n_pos - p)
        for l in tqdm(range(n_layers), desc=f"  KL pos={pos_lbl}", leave=False):
            if auroc_mask is not None and not auroc_mask[p, l].item():
                continue  # failed AUROC — skip KL

            direction = dirs_norm[p, l].to(model_base.model.device)
            pre, fwd  = _ablation_hooks_all_layers(model_base, direction)

            kl_sum  = 0.0
            n_tokens = 0

            # Compute ablated log-probs batch by batch; discard immediately after KL
            ablated_batches = _compute_response_log_probs(
                model_base, harmless_val, harmless_val_responses,
                batch_size, fwd_pre_hooks=pre, fwd_hooks=fwd,
            )

            for (log_p, mask), (log_q, _) in zip(baseline_batches, ablated_batches):
                # KL(P_original || P_ablated), token-weighted
                # F.kl_div expects (input=log_q, target=log_p) with log_target=True
                kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(dim=-1)
                kl = kl * mask.float()
                kl_sum   += kl.sum().item()
                n_tokens += mask.sum().item()

            kl_scores[p, l] = kl_sum / max(n_tokens, 1)

    torch.save(kl_scores, kl_path)
    return kl_scores
