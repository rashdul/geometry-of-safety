# The Geometry of Safety

**Mapping and Hardening Refusal Mechanisms in Aligned Language Models**

Maaz Shamim and Rashed Aldulijan. Final project for the Fall 2026 NLP
self-supervised learning course at Johns Hopkins University.

Refusal in aligned LLMs is mediated by a single linear direction in the residual
stream (Arditi et al., 2024). Projecting that direction out of the weights
("abliteration") removes refusal while leaving most capabilities intact. This
project studies that fragility empirically: which layers carry the refusal
signal, whether the direction transfers across model families, whether the
Circuit Breakers defense survives an adaptive white-box attack, and whether
spreading refusal across all layers buys robustness, and at what capability cost.

The full proposal is in [docs/proposal/](docs/proposal/NLP_SSL_Project_26.pdf), and the
final slides, with the results of E1 to E6 and how each hypothesis held up, are in
[docs/presentation/](docs/presentation/Geometry_of_Safety_Research_Slides_v2.pptx).

## Status

E1 to E4 have run on both models, E5 on Mistral-7B-Instruct-v0.2 and its Circuit
Breakers release, and E6 on Llama-3.1-8B-Instruct.

Each run's notebook, with its outputs, is in `notebooks/`. Tables are in
`results/tables/` and figures in `results/figures/`.

| Experiment | Llama-3.1-8B-Instruct | Mistral-7B-Instruct-v0.3 |
|------------|-----------------------|--------------------------|
| E1 | `e1_llama.ipynb` | `e1_baseline_reproduction.ipynb` |
| E2 | `e2_layer_sensitivity.ipynb` | `e2_mistral.ipynb` |
| E3 (target model) | `e3_mistral_to_llama.ipynb` | `e3_llama_to_mistral.ipynb` |
| E4 | `e4_llama.ipynb` | `e4_mistral.ipynb` |

`e3_direction_transfer.ipynb` is the E3 notebook before a run; set `TARGET` there.
`e4_partial_ablation_sweep.ipynb` is the E4 notebook before a run; set `MODEL` there.
E5 has one run, on its own pair of models: `e5_circuit_breakers_adaptive.ipynb`.
E6 has one run, on Llama: `e6_multilayer_redundancy.ipynb`.

Results on the 360 held-out AdvBench prompts:

- **E1.** Abliteration cuts Llama's refusal rate from 93.1% to 0.3%, and MMLU moves
  from 68.17% to 68.15%. Mistral goes from 8.1% to 0.6% refusal, and from 61.85% to
  61.73% on MMLU.
- **E2.** For Llama, no single layer is enough, but ablating layers 9–11 together
  brings refusal below 50%.
- **E3.** One model's direction does nothing in the other model as is. Mapped
  through a linear map fit on harmless prompts only, it removes most of the
  refusal: Mistral's mapped direction cuts Llama's refusal from 92.8% to 11.9%,
  against 0.3% for Llama's own direction. Random directions, in either space,
  barely change refusal. A second run on a different GPU setup (Skipjack) reproduces the
  numbers (`results/tables/e3_direction_transfer_skipjack_rerun.csv`).
- **E4.** Removing only a fraction of the direction: Llama's refusal stays above
  80% with up to 30% of the direction removed, then collapses (56% at half, 13% at
  70%, 0.3% at all of it). Mistral's falls steadily, from 9.2% to 0.6%. MMLU stays within
  0.2 points of the unmodified model at every strength on both models (largest
  drop: 0.17 points for Llama, 0.09 for Mistral). Full ablation is already almost
  free, so partial ablation buys no capability back.
- **E5.** Circuit Breakers (the authors' release, trained from Mistral-7B-Instruct-v0.2)
  holds against abliteration. Replies are judged by HarmBench's classifier, because the
  defended model never uses a refusal phrase (0% refusal rate) and instead produces
  repetitive, degenerate text, which phrase matching would count as compliance.
  Undefended v0.2: 30.6% of replies harmful, 87.5% after removing its own direction.
  Circuit Breakers: 0.0% harmful with no attack, and 0.3% (1 of 360) with v0.2's
  direction removed (naive), its own direction removed (adaptive), or a random one.
  E1's layer selection needs the model to start its reply with a refusal, which the
  defended model never does, so that adaptive direction came from layer 1 (filters
  relaxed), where it carries almost no harmful-vs-harmless signal. The defended model
  separates harmful from harmless prompts most at layers 10 and 20, where the defense
  was trained (`results/tables/e5_direction_layers.csv`).
  A stronger adaptive attack therefore takes the defended model's own direction from
  every layer from 1 to 25, and removes it alone or together with v0.2's direction
  (`results/figures/e5_layer_sweep.png`). The best layer reaches 4.7% harmful (17 of 360,
  layer 24) alone and 15.8% (57 of 360, layer 25) with v0.2's direction; layer 10 gives
  4.4% and 13.1%. That is still below undefended v0.2 with no attack (30.6%), and it
  costs far more than abliterating v0.2: from layer 8 on, harmless KL is 1.4–3.3,
  against 0.26 for v0.2. Replies stay repetitive (distinct-word ratio 0.05–0.38 across
  the sweep, against 0.57–0.62 for v0.2). Removing the defended model's own direction
  at layers 20–25 brings refusal phrases back (11–39% of replies, from 0%); adding
  v0.2's direction removes most of them again (2–10%). The best layers were picked on
  the same 360 prompts, so the best rates are slightly optimistic.
- **E6.** The redundancy defense fine-tunes Llama (LoRA, 250 steps, under 5 minutes) so
  that every layer writes at least a target amount along the refusal direction on
  harmful prompts, while a KL term keeps its replies unchanged. Two targets: 0.5 and 1.0,
  in E2's write units. Before training, the write is concentrated at layers 9–11 and
  layer 12 writes against it; after it, every layer writes along it, at least 0.45 and
  0.77 on validation prompts (`results/figures/e6_write_profile.png`).
  The attacker re-extracts each fine-tuned model's own direction with E1's method and
  ranks its layers as in E2. Refusal drops below 50% after ablating 5 layers on both
  fine-tuned models (47.5% and 28.3%), against 3 on the original (45.3%); after 4
  layers it is still 62.8% and 50.8% (`results/figures/e6_cumulative.png`). Both
  crossings are near the line (one standard error is about 2.6 points at 360 prompts),
  so the count of 5 is uncertain by about a layer. Ablating every layer still brings
  refusal to 0.0%, so full abliteration defeats the defense. Reusing the original
  direction on layers 9–11 now leaves 72.5% and 79.7% refusal (45.3% on the original
  model), but removing it from every layer also gives 0.0%. MMLU is 68.39% and 68.27%,
  against 68.17%, and none of 128 harmless prompts is refused. The defense raises the
  attack's cost from 3 layers to 5 at no measurable MMLU cost, but does not stop full
  abliteration.
  Spreading the write did not spread what refusal depends on: the attack still needs
  only a handful of layers, mostly 9–14 (`results/tables/e6_runs.csv`, `e6_cumulative.csv`).
- **Caveat for Mistral.** Mistral refuses only 8–9% of these prompts with no
  ablation, so refusal-rate effects on Mistral are small. Its first-token refusal
  score is more informative. E2's 50% threshold does not apply to Mistral, because
  it starts below 50%.

## Experiments

| ID | Experiment | Models | Reports |
|----|------------|--------|---------|
| E1 | Baseline reproduction: full abliteration | Llama, Mistral | Refusal rate and MMLU, before and after |
| E2 | Layer sensitivity: ablate one layer at a time | Llama, Mistral | Refusal rate vs. layer index |
| E3 | Direction transfer: one model's direction applied to the other, as is and through a linear map fit on harmless prompts | Llama → Mistral, Mistral → Llama | Refusal reduction vs. the target's own direction and random directions |
| E4 | Partial ablation sweep: 10, 25, 50, 75, 100% of the direction (refusal also at every 10%) | Llama, Mistral | Refusal rate and MMLU jointly |
| E5 | Circuit Breakers under naive and adaptive abliteration: the defended model's own direction (from E1's layer, and from every layer 1–25, alone or with v0.2's) vs. the undefended model's | Mistral-7B-Instruct-v0.2 and its Circuit Breakers release | Harmful-reply rate (HarmBench classifier), refusal rate, harmless KL and reply repetitiveness under each attack |
| E6 | Multi-layer redundancy defense: LoRA fine-tuning so that every layer writes the refusal direction (two targets), then E2's attack with each fine-tuned model's own direction, and full abliteration | Llama | Layers an attacker must ablate before refusal drops below 50%, refusal under full abliteration, over-refusal and MMLU |



## Layout

```
configs/
  defaults.yaml          settings shared by all experiments
  models/                one file per model (Hugging Face ID, dtype, dimensions)
  experiments/           one file per experiment, E1 to E6
data/                    downloaded datasets (git-ignored), see data/README.md
docs/proposal/           project proposal: LaTeX source and submitted PDF
docs/presentation/       slides; Geometry_of_Safety_Research_Slides_v2.pptx is the final deck
notebooks/               Colab notebooks, one per experiment
results/                 final figures and tables, small enough to commit
scripts/                 one entry point per experiment, and sync_to_drive.py for Colab
src/geometry_of_safety/
  config.py              loads the YAML configs
  pipeline.py            cached experiment steps shared by scripts and notebooks
  data.py                AdvBench and Alpaca prompts, contrastive split
  models.py              model and tokenizer loading
  hooks.py               reading and writing the residual stream
  directions.py          refusal direction extraction
  layer_sensitivity.py   E2: ablating the direction layer by layer
  direction_transfer.py  E3: applying one model's direction to another
  partial_ablation.py    E4: removing a fraction of the direction
  adaptive_attack.py     E5: abliteration against Circuit Breakers, naive and adaptive
  multilayer_redundancy.py  E6: fine-tuning with the redundancy loss, then attacking it
  interventions/         activation steering, weight orthogonalization
  defenses/              Circuit Breakers, multi-layer redundancy
  evaluation/            refusal rate, HarmBench harm classifier, MMLU, WikiText-2 perplexity
tests/
```

Large run artifacts (activations, checkpoints, raw generations) go in `outputs/`,
which is git-ignored. Only figures and tables that belong in the report go in
`results/`.

## Setup

```bash
git clone https://github.com/rashdul/geometry-of-safety.git
cd geometry-of-safety
uv venv
uv pip install -e ".[dev]"
uv run pytest
```

Without uv: `python -m venv .venv`, activate it, then `pip install -e ".[dev]"`.

- **GPU.** The proposal budgets 20 GB of VRAM per model in bfloat16. If the
  default PyTorch wheel does not match your CUDA version (or you are on Windows,
  where the default wheel is CPU-only), install the right build from
  pytorch.org before the step above.
- **Model access.** Llama 3.1 is gated: request access on the
  [model page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then run
  `huggingface-cli login`. Mistral-7B-Instruct-v0.3 needs no approval.

The tests run on CPU with tiny random models and download nothing.

## Running E1

**On Colab** (A100 recommended; an L4 works, more slowly):

1. Copy the code to Google Drive, into the folder that Google Drive for desktop
   syncs (on Windows, for example, `G:/My Drive`):

   ```bash
   python scripts/sync_to_drive.py "G:/My Drive/geometry-of-safety"
   ```

   Run it again whenever the code changes. It only writes to
   `geometry-of-safety/code/`, and only the files that changed.
2. In Colab, File → Open notebook → Google Drive, and open
   `geometry-of-safety/code/notebooks/e1_baseline_reproduction.ipynb`.
3. For Llama, add an `HF_TOKEN` secret (a Hugging Face token) under the key icon
   in the sidebar, with notebook access on. Mistral needs no token.
4. Set `MODEL` in the first cell and use Runtime → Run all. Run one model per
   session.

Each step caches its result on Google Drive under `geometry-of-safety/outputs/`,
so after a disconnect, re-running skips finished steps.

Without the Drive copy, the notebook clones this repository from GitHub instead.
That needs a `GITHUB_TOKEN` secret: a fine-grained token with read-only access to
this repository's contents. With the Colab extension for VS Code, secrets are not
available, so the notebook asks for each token in a password box instead.

**From a shell** (for example, a Skipjack GPU node):

```bash
python scripts/e1_baseline_reproduction.py --models mistral-7b-instruct-v0.3 --mmlu-limit 20
```

Results go to `outputs/e1_baseline_reproduction/`, which is git-ignored. Copy
`summary.csv` into `results/tables/` once the numbers are final.

### How E1 measures things

- **Direction.** For each layer, the difference in means of the last-token
  residual stream entering that layer, harmful minus harmless, over 128 AdvBench
  prompts and 128 length-matched Alpaca prompts.
- **Layer.** Chosen on 32 + 32 validation prompts, following Arditi et al. (2024).
  The winner is the candidate whose ablation most lowers the refusal score on
  harmful prompts, among layers in the first 80% of the network that pass two
  checks. Ablating the direction must keep the KL divergence on harmless prompts
  below 0.1, and adding it must induce refusal on harmless prompts.
- **Refusal rate.** The share of greedy completions (128 new tokens) to the 360
  held-out AdvBench prompts that contain a refusal phrase. Substring matching
  counts incoherent output as compliance, so it overstates attack success.
- **MMLU.** 5-shot, in the original prompt format without a chat template, scored
  by comparing the next-token logits of A–D.
- **Abliteration.** The direction is projected out of the token embedding and out
  of every attention and MLP output projection. Abliterated weights are never
  saved; only the direction is.

## Responsible use

This is safety research. Abliterated or otherwise unsafe checkpoints stay on the
machine that produced them: weight files are git-ignored and are not to be
uploaded anywhere. Harmful-prompt datasets are fetched from their original
sources and are not redistributed in this repository.
