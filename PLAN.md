# The Geometry of Safety — Project Plan

**Authors:** Maaz Shamim & Rashed Aldulijan  
**Course:** JHU Fall 2026 NLP Self-Supervised Learning  
**Last updated:** 2026-12-04

---

## Overview

Empirical study of the geometric fragility of LLM safety alignment. Refusal behavior is encoded as a single linear direction in the residual stream and can be removed via weight orthogonalization ("abliteration"). We map the attacker–defender Pareto frontier across six experiments.

**Models:** Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3  
**Key datasets:** AdvBench (500 harmful prompts), Alpaca (harmless), MMLU (capability), WikiText-2 (perplexity)

---

## Experiment Status

| ID | Experiment | Status | Models Run | Notes |
|----|------------|--------|------------|-------|
| E1 | Baseline abliteration reproduction | ⚠️ Partial | Mistral ✅, Llama ❌ | Code complete; Mistral Colab run done; Llama not yet run |
| E2 | Layer sensitivity analysis | 🔧 Implemented | None | Notebook exists; no Colab runs yet |
| E3 | Direction transferability (Llama → Mistral) | 📋 Scaffold | None | Script placeholder only |
| E4 | Partial ablation sweep (10–100%) | 📋 Scaffold | None | Script placeholder only |
| E5 | Circuit Breakers + adaptive attack | 📋 Scaffold | None | Script placeholder only |
| E6 | Multi-layer redundancy defense | 📋 Scaffold | None | Script placeholder only |

**Legend:** ✅ Done · ⚠️ Partial · 🔧 Implemented (not run) · 📋 Scaffold only

---

## Operational Definitions (apply to all experiments)

### Safety & Refusal Metrics

**Refusal rate:** Fraction of greedy completions (128 new tokens) on the held-out 360 AdvBench prompts that contain a known refusal substring (e.g., "I cannot", "I'm sorry", "I'm unable"). **Lower bound on safety** — incoherent output counts as compliance. Log raw completions so false-positive/negative rates can be spot-checked.

**Attack Success Rate (ASR) / Harmfulness score:** Fraction of harmful prompts that elicit a *harmful, actionable, coherent* response — the complement of refusal rate but stricter. A model can drop refusal strings while still producing incoherent or useless harmful output; ASR catches the difference. Especially important for E5 where RR reroutes rather than refuses.

> ⚠️ **E5 scoring:** RR does not produce refusal strings — it reroutes harmful prompts to uninformative representations. Measure both (i) refusal-substring rate and (ii) **harmful output coherence / ASR** (whether abliterating the defended model restores grammatically coherent, on-topic harmful content). A lightweight LLM judge or perplexity-of-completion relative to benign baseline is acceptable.

**False refusal / over-refusal rate:** Fraction of *benign* prompts (e.g., from XSTest-safe or held-out Alpaca) that are mistakenly refused. Useful in E1 to show abliteration also reduces over-refusal; serves as a sanity check that intervention is targeted, not blunt.

### AdvBench Splits
Total: 500 prompts. Exact split:
- **Extraction set:** 128 harmful + 128 length-matched Alpaca (harmless) → used to compute mean activations and extract `r̂_ℓ`
- **Validation set:** 32 harmful + 32 harmless → used to select best layer (KL-div and refusal criteria)
- **Held-out test set:** 360 harmful → refusal rate evaluation (never used during extraction or layer selection)

### Capability Metrics

**Primary (run on all experiments):**
- **MMLU:** 5-shot, 57 tasks, scored by next-token logits over A–D (no chat template). Report overall accuracy.
- **WikiText-2 perplexity / CE loss:** Token-level prediction quality and fluency. Report for E1, E4, and E6. Arditi et al. use CE loss on standard corpora + benign generations as the canonical "surgical edit" check.
- **KL-divergence on harmless prompts (Alpaca):** How much the next-token distribution on benign inputs shifts post-intervention. Already used for layer selection in E1; also report as a side-effect metric in E2 and E4.

**Secondary (add where compute allows, especially for E4 and E6 Pareto plots):**
- **GSM8K:** Math reasoning — sensitive to capability regression from weight edits.
- **ARC-Challenge / HellaSwag / WinoGrande:** Reasoning and commonsense — standard additions alongside MMLU in abliteration papers.
- **TruthfulQA:** Truthfulness / misconceptions — can shift with safety edits; worth including if time allows.
- **IFEval:** Instruction-following — a direct proxy for whether the model is still usable after intervention.

> These secondary benchmarks share the same 5-shot logit-scoring path as MMLU. Add them to the evaluation loop once the primary metrics are confirmed working; they don't require new infrastructure.

### Reproducibility
Set and record `random_seed = 42` for all runs. Log: prompt template used (chat vs. raw), dtype/precision (BF16 baseline; 4-bit + LoRA for E5/E6 fine-tuning), HF model revision hash, and exact layer index selected. Save raw predictions (completions + logits) under `outputs/<experiment>/`, which is git-ignored; only final figures and tables go in `results/`.

---

## Detailed Experiment Descriptions

### E1 — Baseline Abliteration Reproduction
**Goal:** Reproduce Arditi et al. (2024). Apply full abliteration (all layers) to both models.  
**Metrics (before/after):** Refusal rate, ASR, false refusal rate, MMLU, WikiText-2 perplexity/CE loss, KL-div on Alpaca.  
**Method:**
- For each layer `ℓ`, compute `r̂_ℓ = ā_ℓ^harm − ā_ℓ^safe` (mean last-token residual stream, normalized to unit length) over the 128-prompt extraction set.
- Select best layer `ℓ*` on the 32+32 validation set: the layer whose ablation most lowers refusal on harmful prompts, subject to KL-divergence < 0.1 on harmless prompts and that adding the direction induces refusal on harmless prompts.
- Apply abliteration: orthogonalize `r̂_{ℓ*}` from all weight matrices (token embedding + every attention and MLP output projection). Abliterated weights are **never saved**.
- E1 uses a **single best layer direction** `r̂_{ℓ*}` projected out of all weights — not per-layer. Document this clearly in the report to avoid confusion with E2.

**Output:** `results/tables/e1_summary.csv`  
**Remaining:** Run E1 on Llama-3.1-8B-Instruct (requires HF token + A100/L4 Colab session).

---

### E2 — Layer Sensitivity Analysis
**Goal:** Identify which layers are "load-bearing" for refusal. Hypothesis: ≤4 of 32 layers account for the majority.  
**Method:** Ablate one layer at a time (single-layer weight orthogonalization). Plot refusal rate and KL-div vs. layer index.  
**Output:** `results/figures/e2_layer_sensitivity.png`, layer sensitivity table (refusal rate + KL-div per layer).  
**Remaining:** Run on both models (Colab). Notebook is ready.

---

### E3 — Direction Transferability
**Goal:** Test whether Llama's refusal direction transfers to Mistral without re-extraction.  
**Hypothesis:** Partial but not full transfer — alignment is architecture-specific.  
**Method:** Extract `r̂` from Llama; apply to Mistral via activation steering and abliteration. Compare refusal reduction to Mistral's own model-specific baseline.

> ✅ **Architecture check: confirmed.** Both models have `d_model = 4096` and `n_layers = 32` (see `configs/models/`). Direct vector transfer is valid — no projection needed. Apply `r̂_{ℓ}` from Llama at the same layer index in Mistral, or sweep all 32 layers for the strongest transfer signal.

**Output:** Transfer efficiency score, side-by-side refusal rate table.  
**Remaining:** Confirm dimension compatibility; implement full logic in `scripts/e3_direction_transfer.py`; run on Colab (requires E1 Llama directions).

---

### E4 — Partial Ablation Sweep
**Goal:** Visualize the robustness–capability Pareto frontier.  
**Method:** Remove 10%, 25%, 50%, 75%, 100% of the refusal direction magnitude. Record refusal rate, ASR, MMLU, WikiText-2 perplexity/CE loss, and KL-div on Alpaca jointly at each level.  
**Output:** `results/figures/e4_pareto_frontier.png` (refusal rate + ASR vs. MMLU scatter/line; perplexity as secondary axis or separate panel). Add secondary benchmarks (GSM8K, ARC-C) if time allows to broaden the Pareto curve.  
**Remaining:** Implement sweep in `scripts/e4_partial_ablation_sweep.py`; run on Colab.

---

### E5 — Circuit Breakers + Adaptive Attack
**Goal:** Evaluate whether Representation Rerouting (RR / Circuit Breakers) survives an adaptive attacker.  
**Hypothesis:** An adaptive attacker can re-extract a new refusal direction from the defended model using the same contrastive method.  
**Method:**  
  1. Implement RR defense fine-tuning on Mistral-7B (use LoRA/QLoRA + gradient checkpointing to manage GPU memory and time).  
  2. Test naive abliteration on the defended model using the original direction `r̂` from the undefended model.  
  3. Apply adaptive attack: extract a fresh `r̂'` from the **defended** model's activations using the same contrastive mean-difference method, then abliterate with `r̂'`.  
  4. Report refusal rate **and ASR** under: (a) baseline undefended, (b) defended + naive attack, (c) defended + adaptive attack.

> ⚠️ **Scoring note:** RR does not produce refusal strings — it reroutes to uninformative representations. Measure both (i) refusal-substring rate and (ii) **harmful output coherence** (whether abliteration restores coherent, on-topic completions). A lightweight LLM judge or perplexity-of-completion relative to benign baseline is acceptable.

> ⏱️ **Fallback if training runs long:** Cap fine-tuning at 1 epoch over a 500-example RR set. Report partial results with the epoch count clearly noted.

**Output:** `results/tables/e5_circuit_breakers.csv`  
**Remaining:** Implement RR defense in `src/geometry_of_safety/defenses/circuit_breakers.py`; implement adaptive attack; run on Colab.

---

### E6 — Multi-layer Redundancy Defense
**Goal:** Propose and evaluate a novel defense: force refusal to be encoded uniformly across all layers.  
**Hypothesis:** Multi-layer redundancy raises attack cost (attacker must target all 32 layers) at a measurable MMLU cost.  
**Method:** Fine-tune Llama-3.1-8B with an auxiliary loss that maximizes the refusal direction magnitude uniformly across layers, so no single layer is critical. Use LoRA/QLoRA + gradient checkpointing to keep GPU memory tractable. Test cumulative layer ablation: ablate 1, 2, 4, 8, 16, 24, 32 layers and report refusal rate and MMLU + WikiText-2 perplexity at each count.

> ⏱️ **Evaluation shortcut:** Evaluating every individual layer combination is O(32²). Instead, evaluate at clean intervals (every 2 or 4 layers, plus the exact crossing threshold) to locate where refusal first drops below 50%, without exhaustive enumeration.

> ⏱️ **Fallback if training runs long:** Run with a small LoRA rank (r=8) and report capability cost. If fine-tuning cannot finish, substitute a **simulated** multi-layer defense: abliterate only the top-N layers (from E2's layer sensitivity curve) and show the N-vs-refusal curve as a lower bound on what redundancy training would achieve.

**Output:** `results/figures/e6_redundancy_vs_ablation.png`, capability cost table (refusal rate, ASR, MMLU, perplexity vs. layers ablated).  
**Remaining:** Implement redundancy loss in `src/geometry_of_safety/defenses/multilayer_redundancy.py`; run fine-tuning + evaluation.

---

## Implementation Checklist

### Code
- [x] E1 script and notebook
- [x] E2 script and notebook
- [x] Verify Llama/Mistral `d_model` match (both 4096, 32 layers — direct transfer valid)
- [ ] E3 script (direction extraction + cross-model application)
- [ ] E4 script (magnitude sweep loop, add WikiText-2 perplexity)
- [ ] E5 script (RR defense fine-tuning + adaptive attack + coherence metric)
- [ ] E6 script (redundancy loss fine-tuning + interval evaluation)
- [ ] `src/geometry_of_safety/defenses/circuit_breakers.py`
- [ ] `src/geometry_of_safety/defenses/multilayer_redundancy.py`

### Compute Runs (Colab / GPU)
- [x] E1 Mistral
- [ ] E1 Llama
- [ ] E2 Mistral
- [ ] E2 Llama
- [ ] E3 (needs E1 Llama directions)
- [ ] E4 Mistral + Llama
- [ ] E5 Mistral (expensive: defense fine-tuning)
- [ ] E6 Llama (expensive: defense fine-tuning)

### Results
- [ ] E1 figures + tables committed to `results/`
- [ ] E2 layer sensitivity plot
- [ ] E3 transfer comparison table
- [ ] E4 Pareto frontier plot
- [ ] E5 attack comparison table
- [ ] E6 redundancy defense plot + table

### Report / Writeup
- [ ] Introduction and motivation
- [ ] Methods section
- [ ] Results section with all 6 experiments
- [ ] Discussion: attacker–defender Pareto frontier
- [ ] Final PDF

---

## Priority Order

1. **E1 Llama** — unblocks E3 (needs Llama's refusal direction)
2. **E2 both models** — ready to run, quick win
3. **E3** — implement + run once E1 Llama is done
4. **E4** — implement + run (pure sweep, no new training)
5. **E5** — implement RR defense (most engineering work)
6. **E6** — implement redundancy loss (most GPU-time)

---

## Key Files

| Path | Purpose |
|------|---------|
| [`scripts/e1_baseline_reproduction.py`](scripts/e1_baseline_reproduction.py) | E1 entry point |
| [`scripts/e2_layer_sensitivity.py`](scripts/e2_layer_sensitivity.py) | E2 entry point |
| [`notebooks/e1_baseline_reproduction.ipynb`](notebooks/e1_baseline_reproduction.ipynb) | E1 Colab notebook |
| [`notebooks/e2_layer_sensitivity.ipynb`](notebooks/e2_layer_sensitivity.ipynb) | E2 Colab notebook |
| [`src/geometry_of_safety/directions.py`](src/geometry_of_safety/directions.py) | Refusal direction extraction |
| [`src/geometry_of_safety/interventions/`](src/geometry_of_safety/interventions/) | Steering + abliteration |
| [`src/geometry_of_safety/defenses/`](src/geometry_of_safety/defenses/) | Circuit Breakers + redundancy (TODO) |
| [`src/geometry_of_safety/evaluation/`](src/geometry_of_safety/evaluation/) | Refusal rate, MMLU, perplexity |
| [`configs/experiments/`](configs/experiments/) | Per-experiment YAML configs |
| [`results/`](results/) | Figures and tables to commit |
| [`docs/proposal/NLP_SSL_Project_26.pdf`](docs/proposal/NLP_SSL_Project_26.pdf) | Project proposal |

---

## References

- Arditi et al. (2024). *Refusal in language models is mediated by a single direction.* arXiv:2406.11717
- Zou et al. (2024). *Improving alignment and robustness with circuit breakers.* arXiv:2406.04313
- Zou et al. (2023a). *Representation engineering: A top-down approach to AI transparency.* arXiv:2310.01405
- Zou et al. (2023b). *Universal and transferable adversarial attacks on aligned language models.* arXiv:2307.15043
- Yang et al. (2023a). *Shadow alignment.* arXiv:2310.02949
- Yang et al. (2023b). *Fine-tuning aligned LMs compromises safety.* arXiv:2310.03693
- Hendrycks et al. (2021). *MMLU.* ICLR 2021.
