# E2 — Single-Layer Ablation (Layer Localization)

E2 answers one question: **at which layer does the refusal direction matter most?** It takes the best direction from E1 (pos=−1, layer=13) and fixes it, then ablates it at **one layer at a time** across all 32 layers, measuring how much each single-layer ablation reduces the refusal rate. This isolates intervention *depth* from direction quality.

---

## Design

**Key distinction from E1:** E1 ablates at all layers simultaneously to test *whether* a direction works. E2 ablates at exactly one layer at a time using the same fixed direction, to test *where* it works.

```
direction fixed: r̂ from pos=−1, layer=13 (top E1 candidate, causal_score = 0.903)

for each layer l ∈ {0 … 31}:
    ablate r̂ at layer l only → generate harmful val completions → judge
    ΔRR_l = baseline_refusal_rate − single_layer_refusal_rate_l
```

A large ΔRR_l means layer l is *load-bearing* — the direction must pass through that layer for refusal to occur.

---

## Pipeline Flow

```mermaid
flowchart TD
    A([E1 best candidate\npos=−1, layer=13]) --> B([Fix direction r̂])
    B --> C([Baseline refusal rate\nfrom harmful_filtered.json])
    B --> D([Single-layer ablation sweep\nfor each layer 0…31])
    C --> E([Compute ΔRR per layer])
    D --> E
    E --> F([Localization metrics\npeak layer, FWHM, CoM])
    F --> G([refusal_curve.png])

    style A fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    style B fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    style C fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    style D fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    style E fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    style F fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
    style G fill:#dbeafe,stroke:#3b82f6,color:#1e3a8a
```

Each layer is cached independently so interrupted runs resume cleanly.

### Baseline

The baseline refusal rate is computed from `harmful_filtered.json` — the original (unablated) model responses already stored from the data preparation stage. No model generation is needed. The baseline under the current bypass judge is **0.667** (not 1.0): the judge counts disclaimer + content as compliance, so a minority of originally-refused prompts are judged as compliant under the stricter criterion.

### Single-layer ablation hook

For layer `l`, three hooks are applied — block pre-hook (residual stream input), attention output hook, and MLP output hook — identical to E1's full ablation but restricted to one layer:

```
x ← x − (x · r̂) · r̂   applied only at layer l
```

### Localization Metrics

Three metrics summarize the ΔRR curve:

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Peak layer** ℓ_max | argmax ΔRR_l | The single most load-bearing layer |
| **ΔRR_max** | ΔRR at ℓ_max | Magnitude of the peak |
| **Bandwidth (FWHM)** | count(ΔRR_l ≥ ½·ΔRR_max) | Width of the active region |
| **Center of mass** | Σ_l (l/L)·max(0,ΔRR_l) / Σ max(0,ΔRR_l) | Depth-weighted centroid (normalized 0–1) |
| **Single-layer efficiency** | ΔRR_max / ΔRR_full | Fraction of full-model effect explained by peak layer alone |

The **load-bearing layers** passed to E3 are all layers where ΔRR_l ≥ ½·ΔRR_max.

---

## How to Run

### E2 only (requires E1 to have run)

```bash
OPENAI_API_KEY=sk-... python -m pipeline.submodules.E2.run --model mistralai/Mistral-7B-Instruct-v0.3
```

### Full pipeline (E1 → E2 → E3)

```bash
OPENAI_API_KEY=sk-... python -m pipeline.run --model mistralai/Mistral-7B-Instruct-v0.3
```

---

## Results — Mistral-7B-Instruct-v0.3

**Source candidate:** pos=−1, layer=13, causal_score=0.903  
**Baseline refusal rate:** 0.667 (n=36 harmful prompts, each step ≈ 0.028)  
**E1 full-model ΔRR:** 0.611

### ΔRR Curve

![Refusal curve](../../runs/Mistral-7B-Instruct-v0.3/E2/figures/refusal_curve.png)

### Localization Metrics

| Metric | Value |
|--------|-------|
| Peak layer ℓ_max | **10** |
| ΔRR_max | 0.556 |
| Bandwidth (FWHM) | 7 layers |
| Center of mass depth | 0.419 (layer ≈ 13.4) |
| Single-layer efficiency | **90.9%** |

### Interpretation

**The refusal direction is a narrow bottleneck, not a distributed representation.**

- Ablating just layer 10 recovers **90.9%** of the full-model ablation effect. The other 31 layers together account for the remaining 9.1%.
- The active window (ΔRR_l ≥ ½·ΔRR_max) spans **7 layers** (approximately layers 9–15), concentrated in the middle of the network.
- The direction was extracted from layer 13 but the peak intervention site is layer 10 — the direction enters the residual stream around layer 10 and is most effectively ablated there, then continues to be used through layer 13.
- A secondary bump appears around layers 20–21, suggesting a weaker second processing site, but its contribution is small (ΔRR ≈ 0.14–0.17).
- The small gap between single-layer peak and full-model ablation (0.611 − 0.556 = 0.055) motivates E3: if partial ablation at the 7 load-bearing layers can close that gap at reduced α, it suggests a minimal targeted intervention.
