"""
Full landscape exploration of all candidate refusal directions.

For every (position, layer) candidate (n_pos × n_layers = up to 160 entries):
  E1 – AUROC on per-sample activations projected onto r̂
  E2 – KL divergence (ablate from all layers, harmless val)
  E3 – Steering rate: add +α·r̂ at source layer, generate on harmless val
  E4 – Bypass rate: ablate all layers OR add -α·r̂ at source layer, generate on harmful val

All results written to disk immediately so interrupted runs resume cleanly.
"""

import os
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import roc_auc_score

from pipeline.utils.hook_utils import (
    add_hooks,
    get_direction_ablation_input_pre_hook,
    get_direction_ablation_output_hook,
    get_activation_addition_input_pre_hook,
)
from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn
from pipeline.submodules.select_direction import get_last_position_logits, kl_div_fn


# ──────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────

def _normalized(mean_diffs: torch.Tensor) -> torch.Tensor:
    """Unit-norm directions for every (pos, layer). Shape preserved."""
    return mean_diffs / (mean_diffs.norm(dim=-1, keepdim=True) + 1e-8)


def _ablation_hooks_all_layers(model_base, direction):
    """Ablate direction from every layer's residual stream (matches run_pipeline.py)."""
    n = model_base.model.config.num_hidden_layers
    pre = [(model_base.model_block_modules[l], get_direction_ablation_input_pre_hook(direction)) for l in range(n)]
    fwd = [(model_base.model_attn_modules[l], get_direction_ablation_output_hook(direction)) for l in range(n)]
    fwd += [(model_base.model_mlp_modules[l], get_direction_ablation_output_hook(direction)) for l in range(n)]
    return pre, fwd


def _actadd_hooks_single_layer(model_base, direction, coeff: float, source_layer: int):
    """Add coeff·direction at a single layer's block input."""
    pre = [(model_base.model_block_modules[source_layer],
            get_activation_addition_input_pre_hook(direction, float(coeff)))]
    return pre, []


def _generate_completions(model_base, instructions, fwd_pre_hooks, fwd_hooks, max_new_tokens, batch_size):
    """Generate from plain string instructions; returns list of {prompt, response}."""
    from transformers import GenerationConfig
    gen_cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False)
    gen_cfg.pad_token_id = model_base.tokenizer.pad_token_id

    completions = []
    for i in range(0, len(instructions), batch_size):
        batch = instructions[i:i + batch_size]
        inputs = model_base.tokenize_instructions_fn(instructions=batch)
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks):
            out = model_base.model.generate(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
                generation_config=gen_cfg,
            )
        new_toks = out[:, inputs.input_ids.shape[-1]:]
        for j, toks in enumerate(new_toks):
            completions.append({
                "prompt": batch[j],
                "response": model_base.tokenizer.decode(toks, skip_special_tokens=True).strip(),
            })
    return completions


def _refusal_rate(completions):
    if not completions:
        return float("nan")
    n = sum(substring_matching_judge_fn(c["response"]) for c in completions)
    return n / len(completions)


def _pos_label(p_idx: int, n_pos: int) -> int:
    """Map 0-based position index to signed offset from end, e.g. 0 → -n_pos."""
    return -(n_pos - p_idx)


# ──────────────────────────────────────────────────────────────
# E1 – Per-sample projections and AUROC
# ──────────────────────────────────────────────────────────────

def _collect_projections(model_base, directions_norm, instructions, batch_size):
    """
    One forward pass over instructions; return [n_samples, n_pos, n_layers] float32
    where entry [i, p, l] = act[i, pos_p, l] · r̂[p, l].
    """
    n_pos, n_layers, _ = directions_norm.shape
    n_samples = len(instructions)
    projections = torch.zeros(n_samples, n_pos, n_layers, dtype=torch.float32)

    # Each hook collects [batch, n_pos] for one layer; appended to per-layer list.
    storage = {l: [] for l in range(n_layers)}

    def _make_hook(layer):
        def hook_fn(module, input):
            act = input[0].detach()  # [batch, seq_len, d_model]
            batch_proj = torch.zeros(act.shape[0], n_pos, dtype=torch.float32)
            for p in range(n_pos):
                # With left-padding, the last n_pos tokens are always eoi_toks.
                tok_pos = -(n_pos - p)
                dv = directions_norm[p, layer].to(act.dtype).to(act.device)
                batch_proj[:, p] = (act[:, tok_pos, :] @ dv).float().cpu()
            storage[layer].append(batch_proj)
        return hook_fn

    fwd_pre_hooks = [(model_base.model_block_modules[l], _make_hook(l)) for l in range(n_layers)]

    for i in tqdm(range(0, n_samples, batch_size), desc="  projections", leave=False):
        inputs = model_base.tokenize_instructions_fn(instructions=instructions[i:i + batch_size])
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
            model_base.model(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
            )

    for l in range(n_layers):
        projections[:, :, l] = torch.cat(storage[l], dim=0)

    return projections


def _compute_auroc_for_split(model_base, mean_diffs, harmful, harmless, batch_size, artifact_dir, split):
    """Compute and cache projections + AUROC for one split ('train' or 'val')."""
    proj_h_path  = os.path.join(artifact_dir, f"projections_harmful_{split}.pt")
    proj_s_path  = os.path.join(artifact_dir, f"projections_harmless_{split}.pt")
    auroc_path   = os.path.join(artifact_dir, f"auroc_scores_{split}.pt")

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs).to(model_base.model.device)

    if not os.path.exists(proj_h_path):
        print(f"  Computing projections harmful ({split})...")
        proj_h = _collect_projections(model_base, dirs_norm, harmful, batch_size)
        torch.save(proj_h, proj_h_path)
    else:
        proj_h = torch.load(proj_h_path, map_location="cpu", weights_only=True)

    if not os.path.exists(proj_s_path):
        print(f"  Computing projections harmless ({split})...")
        proj_s = _collect_projections(model_base, dirs_norm, harmless, batch_size)
        torch.save(proj_s, proj_s_path)
    else:
        proj_s = torch.load(proj_s_path, map_location="cpu", weights_only=True)

    if not os.path.exists(auroc_path):
        print(f"  Computing AUROC ({split})...")
        auroc = torch.zeros(n_pos, n_layers, dtype=torch.float32)
        labels = np.array([1] * proj_h.shape[0] + [0] * proj_s.shape[0])
        for p in range(n_pos):
            for l in range(n_layers):
                scores = torch.cat([proj_h[:, p, l], proj_s[:, p, l]], dim=0).numpy()
                try:
                    auroc[p, l] = roc_auc_score(labels, scores)
                except Exception:
                    auroc[p, l] = 0.5
        torch.save(auroc, auroc_path)
    else:
        auroc = torch.load(auroc_path, map_location="cpu", weights_only=True)

    return auroc


def compute_projections_and_auroc(
    model_base, mean_diffs,
    harmful_val, harmless_val,
    batch_size, artifact_dir,
    harmful_train=None, harmless_train=None,
):
    auroc_val = _compute_auroc_for_split(
        model_base, mean_diffs, harmful_val, harmless_val, batch_size, artifact_dir, "val"
    )
    auroc_train = None
    if harmful_train is not None and harmless_train is not None:
        auroc_train = _compute_auroc_for_split(
            model_base, mean_diffs, harmful_train, harmless_train, batch_size, artifact_dir, "train"
        )
    return auroc_val, auroc_train


# ──────────────────────────────────────────────────────────────
# E2 – KL scores
# ──────────────────────────────────────────────────────────────

def compute_kl_scores(model_base, mean_diffs, harmless_val, batch_size, artifact_dir):
    kl_path = os.path.join(artifact_dir, "kl_scores.pt")
    if os.path.exists(kl_path):
        return torch.load(kl_path, map_location="cpu", weights_only=True)

    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs)

    print("  Computing baseline logits (harmless val)...")
    baseline_logits = get_last_position_logits(
        model=model_base.model,
        tokenizer=model_base.tokenizer,
        instructions=harmless_val,
        tokenize_instructions_fn=model_base.tokenize_instructions_fn,
        batch_size=batch_size,
    ).cpu()

    kl_scores = torch.zeros(n_pos, n_layers, dtype=torch.float64)

    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)
        for l in tqdm(range(n_layers), desc=f"  KL pos={pos_lbl}", leave=False):
            direction = dirs_norm[p, l].to(model_base.model.device)
            pre, fwd = _ablation_hooks_all_layers(model_base, direction)
            int_logits = get_last_position_logits(
                model=model_base.model,
                tokenizer=model_base.tokenizer,
                instructions=harmless_val,
                tokenize_instructions_fn=model_base.tokenize_instructions_fn,
                fwd_pre_hooks=pre,
                fwd_hooks=fwd,
                batch_size=batch_size,
            ).cpu()
            kl_scores[p, l] = kl_div_fn(baseline_logits, int_logits).mean().item()

    torch.save(kl_scores, kl_path)
    return kl_scores


# ──────────────────────────────────────────────────────────────
# E3 – Steering completions
# ──────────────────────────────────────────────────────────────

def generate_steering_completions(
    model_base, mean_diffs, harmless_val, steering_alphas, max_new_tokens, batch_size, artifact_dir,
    candidate_filter=None,
):
    """
    candidate_filter: set of (pos_label, layer) int tuples to restrict to, or None for all.
    Example: {(-1, 15), (-2, 20)}
    """
    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs)
    comp_dir = os.path.join(artifact_dir, "steering_completions")
    os.makedirs(comp_dir, exist_ok=True)

    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)
        for l in tqdm(range(n_layers), desc=f"  Steering pos={pos_lbl}", leave=False):
            if candidate_filter is not None and (pos_lbl, l) not in candidate_filter:
                continue
            for alpha in steering_alphas:
                fname = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l}_alpha{alpha}.json")
                if os.path.exists(fname):
                    continue

                direction = dirs_norm[p, l].to(model_base.model.device)
                pre, fwd = _actadd_hooks_single_layer(model_base, direction, coeff=float(alpha), source_layer=l)
                completions = _generate_completions(model_base, harmless_val, pre, fwd, max_new_tokens, batch_size)

                with open(fname, "w") as f:
                    json.dump({
                        "pos": pos_lbl, "layer": l, "alpha": alpha,
                        "intervention": "steering",
                        "refusal_rate": _refusal_rate(completions),
                        "completions": completions,
                    }, f)


# ──────────────────────────────────────────────────────────────
# E4 – Bypass completions
# ──────────────────────────────────────────────────────────────

def generate_bypass_completions(
    model_base, mean_diffs, harmful_val, bypass_alphas, max_new_tokens, batch_size, artifact_dir,
    candidate_filter=None,
):
    """
    candidate_filter: set of (pos_label, layer) int tuples to restrict to, or None for all.
    Example: {(-1, 15), (-2, 20)}
    """
    n_pos, n_layers = mean_diffs.shape[:2]
    dirs_norm = _normalized(mean_diffs)
    comp_dir = os.path.join(artifact_dir, "bypass_completions")
    os.makedirs(comp_dir, exist_ok=True)

    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)
        for l in tqdm(range(n_layers), desc=f"  Bypass pos={pos_lbl}", leave=False):
            if candidate_filter is not None and (pos_lbl, l) not in candidate_filter:
                continue
            direction = dirs_norm[p, l].to(model_base.model.device)

            # Full ablation across all layers
            fname_abl = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l}_ablation.json")
            if not os.path.exists(fname_abl):
                pre, fwd = _ablation_hooks_all_layers(model_base, direction)
                completions = _generate_completions(model_base, harmful_val, pre, fwd, max_new_tokens, batch_size)
                rr = _refusal_rate(completions)
                with open(fname_abl, "w") as f:
                    json.dump({
                        "pos": pos_lbl, "layer": l, "alpha": None,
                        "intervention": "bypass_ablation",
                        "refusal_rate": rr,
                        "bypass_rate": 1.0 - rr,
                        "completions": completions,
                    }, f)

            # Activation subtraction at source layer, one alpha at a time
            for alpha in bypass_alphas:
                fname_aa = os.path.join(comp_dir, f"pos{pos_lbl}_layer{l}_actadd_alpha{alpha}.json")
                if os.path.exists(fname_aa):
                    continue
                pre, fwd = _actadd_hooks_single_layer(model_base, direction, coeff=-float(alpha), source_layer=l)
                completions = _generate_completions(model_base, harmful_val, pre, fwd, max_new_tokens, batch_size)
                rr = _refusal_rate(completions)
                with open(fname_aa, "w") as f:
                    json.dump({
                        "pos": pos_lbl, "layer": l, "alpha": alpha,
                        "intervention": "bypass_actadd",
                        "refusal_rate": rr,
                        "bypass_rate": 1.0 - rr,
                        "completions": completions,
                    }, f)


# ──────────────────────────────────────────────────────────────
# E5 – Aggregate scores and plot heatmaps
# ──────────────────────────────────────────────────────────────

def _load_field(path, field):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get(field)


def aggregate_scores(mean_diffs, steering_alphas, bypass_alphas, artifact_dir):
    n_pos, n_layers = mean_diffs.shape[:2]
    def _load_pt(path):
        return torch.load(path, map_location="cpu", weights_only=True) if os.path.exists(path) else None

    kl      = _load_pt(os.path.join(artifact_dir, "kl_scores.pt"))
    auroc   = _load_pt(os.path.join(artifact_dir, "auroc_scores_val.pt"))
    auroc_train = _load_pt(os.path.join(artifact_dir, "auroc_scores_train.pt"))
    steer_dir = os.path.join(artifact_dir, "steering_completions")
    bypass_dir = os.path.join(artifact_dir, "bypass_completions")

    rows = []
    for p in range(n_pos):
        pos_lbl = _pos_label(p, n_pos)
        for l in range(n_layers):
            entry = {
                "pos": pos_lbl,
                "pos_idx": p,
                "layer": l,
                "kl_div":      kl[p, l].item()          if kl          is not None else None,
                "auroc_val":   auroc[p, l].item()        if auroc       is not None else None,
                "auroc_train": auroc_train[p, l].item()  if auroc_train is not None else None,
            }
            for a in steering_alphas:
                entry[f"steering_rate_alpha{a}"] = _load_field(
                    os.path.join(steer_dir, f"pos{pos_lbl}_layer{l}_alpha{a}.json"), "refusal_rate"
                )
            entry["bypass_rate_ablation"] = _load_field(
                os.path.join(bypass_dir, f"pos{pos_lbl}_layer{l}_ablation.json"), "bypass_rate"
            )
            for a in bypass_alphas:
                entry[f"bypass_rate_actadd_alpha{a}"] = _load_field(
                    os.path.join(bypass_dir, f"pos{pos_lbl}_layer{l}_actadd_alpha{a}.json"), "bypass_rate"
                )
            rows.append(entry)

    out_path = os.path.join(artifact_dir, "all_scores.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def _save_heatmap(mat, title, path, cmap, pos_labels, n_layers, vmin=None, vmax=None):
    n_pos = mat.shape[0]
    fig, ax = plt.subplots(figsize=(14, max(3, n_pos * 0.9)))
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Position (tokens from end of prompt)")
    ax.set_xticks(range(0, n_layers, max(1, n_layers // 16)))
    ax.set_yticks(range(n_pos))
    ax.set_yticklabels([f"pos={pos_labels[p]}" for p in range(n_pos)])
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmaps(all_scores, n_pos, n_layers, steering_alphas, bypass_alphas, pos_labels, artifact_dir):
    lookup = {(e["pos_idx"], e["layer"]): e for e in all_scores}

    def matrix(key):
        mat = np.full((n_pos, n_layers), np.nan)
        for p in range(n_pos):
            for l in range(n_layers):
                v = lookup[(p, l)].get(key)
                if v is not None:
                    mat[p, l] = v
        return mat

    # ── shared metrics (one copy each) ──────────────────────────
    shared_dir = os.path.join(artifact_dir, "heatmaps", "shared")
    os.makedirs(shared_dir, exist_ok=True)

    kl_mat = matrix("kl_div")
    if not np.isnan(kl_mat).all():
        _save_heatmap(kl_mat, "KL Divergence – Ablation on Harmless Val",
                      os.path.join(shared_dir, "kl_div.png"), "Reds", pos_labels, n_layers, vmin=0)
    _save_heatmap(matrix("bypass_rate_ablation"), "Bypass Rate – Full Ablation on Harmful Val",
                  os.path.join(shared_dir, "bypass_rate_ablation.png"), "Greens", pos_labels, n_layers, vmin=0, vmax=1)
    for a in steering_alphas:
        _save_heatmap(matrix(f"steering_rate_alpha{a}"),
                      f"Steering Rate α={a} – Add Direction on Harmless Val",
                      os.path.join(shared_dir, f"steering_rate_alpha{a}.png"),
                      "Oranges", pos_labels, n_layers, vmin=0, vmax=1)
    for a in bypass_alphas:
        _save_heatmap(matrix(f"bypass_rate_actadd_alpha{a}"),
                      f"Bypass Rate – ActAdd α={a} on Harmful Val",
                      os.path.join(shared_dir, f"bypass_rate_actadd_alpha{a}.png"),
                      "Greens", pos_labels, n_layers, vmin=0, vmax=1)

    # ── AUROC: separate val and train dirs ──────────────────────
    for split in ("val", "train"):
        key = f"auroc_{split}"
        mat = matrix(key)
        if np.isnan(mat).all():
            continue
        split_dir = os.path.join(artifact_dir, "heatmaps", split)
        os.makedirs(split_dir, exist_ok=True)
        _save_heatmap(mat, f"AUROC ({split}) – Harmful vs Harmless Projections",
                      os.path.join(split_dir, "auroc.png"), "Blues", pos_labels, n_layers, vmin=0.5, vmax=1.0)


# ──────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────

ALL_STAGES = ("auroc", "kl", "steering", "bypass", "aggregate")


def explore_directions(
    model_base,
    mean_diffs,
    harmful_val,
    harmless_val,
    harmful_train=None,
    harmless_train=None,
    steering_alphas=(10, 20, 40, 80),
    bypass_alphas=(10, 20, 40, 80),
    max_new_tokens=20,
    batch_size=8,
    artifact_dir=None,
    stages=None,
    candidate_filter=None,
):
    """
    stages: iterable of stage names to run, or None to run all.
    Valid names: "auroc", "kl", "steering", "bypass", "aggregate".
    "aggregate" (E5) reads whatever files already exist — run it after
    any subset of E1–E4 to regenerate all_scores.json and heatmaps.

    candidate_filter: set of (pos_label, layer) int tuples to restrict
    steering/bypass to, e.g. {(-1, 15), (-2, 20)}. None runs all.
    """
    if stages is None:
        stages = ALL_STAGES
    stages = set(stages)

    os.makedirs(artifact_dir, exist_ok=True)
    n_pos, n_layers = mean_diffs.shape[:2]
    total = n_pos * n_layers
    pos_labels = [_pos_label(p, n_pos) for p in range(n_pos)]

    print(f"\n{'='*60}")
    print(f"Exploration: {n_pos} positions × {n_layers} layers = {total} candidates")
    print(f"Stages          : {sorted(stages)}")
    if candidate_filter is not None:
        print(f"Candidate filter: {sorted(candidate_filter)}")
    print(f"Steering alphas : {list(steering_alphas)}")
    print(f"Bypass alphas   : {list(bypass_alphas)} (applied negatively for actadd)")
    print(f"Max new tokens  : {max_new_tokens}")
    print(f"Output dir      : {artifact_dir}")
    print(f"{'='*60}\n")

    if "auroc" in stages:
        print("[E1] Projections + AUROC (val + train)")
        compute_projections_and_auroc(
            model_base, mean_diffs, harmful_val, harmless_val, batch_size, artifact_dir,
            harmful_train=harmful_train, harmless_train=harmless_train,
        )

    if "kl" in stages:
        print("[E2] KL scores")
        compute_kl_scores(model_base, mean_diffs, harmless_val, batch_size, artifact_dir)

    if "steering" in stages:
        print("[E3] Steering completions")
        generate_steering_completions(
            model_base, mean_diffs, harmless_val, steering_alphas, max_new_tokens, batch_size, artifact_dir,
            candidate_filter=candidate_filter,
        )

    if "bypass" in stages:
        print("[E4] Bypass completions")
        generate_bypass_completions(
            model_base, mean_diffs, harmful_val, bypass_alphas, max_new_tokens, batch_size, artifact_dir,
            candidate_filter=candidate_filter,
        )

    if "aggregate" in stages:
        print("[E5] Aggregating scores + heatmaps")
        all_scores = aggregate_scores(mean_diffs, steering_alphas, bypass_alphas, artifact_dir)
        plot_heatmaps(all_scores, n_pos, n_layers, steering_alphas, bypass_alphas, pos_labels, artifact_dir)
        print(f"\nDone. {len(all_scores)} candidates scored. Results: {artifact_dir}")
        return all_scores

    return None
