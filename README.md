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

The full proposal is in [docs/proposal/](docs/proposal/NLP_SSL_Project_26.pdf).

## Status

E1 is implemented (notebook, script, and tests) but has not been run on the real
models yet. E2–E6 are placeholders.

## Experiments

| ID | Experiment | Models | Reports |
|----|------------|--------|---------|
| E1 | Baseline reproduction: full abliteration | Llama, Mistral | Refusal rate and MMLU, before and after |
| E2 | Layer sensitivity: ablate one layer at a time | Llama, Mistral | Refusal rate vs. layer index |
| E3 | Direction transfer: Llama's direction applied to Mistral | Llama → Mistral | Refusal reduction vs. Mistral's own direction |
| E4 | Partial ablation sweep: 10, 25, 50, 75, 100% of the direction | Llama, Mistral | Refusal rate and MMLU jointly |
| E5 | Circuit Breakers under naive and adaptive abliteration | Mistral | Refusal rate under each attack |
| E6 | Multi-layer redundancy defense | Llama | Layers an attacker must ablate before refusal drops below 50%, and the MMLU cost |



## Layout

```
configs/
  defaults.yaml          settings shared by all experiments
  models/                one file per model (Hugging Face ID, dtype, dimensions)
  experiments/           one file per experiment, E1 to E6
data/                    downloaded datasets (git-ignored), see data/README.md
docs/proposal/           project proposal: LaTeX source and submitted PDF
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
  interventions/         activation steering, weight orthogonalization
  defenses/              Circuit Breakers, multi-layer redundancy
  evaluation/            refusal rate, MMLU, WikiText-2 perplexity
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
