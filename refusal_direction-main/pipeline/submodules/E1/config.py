# ──────────────────────────────────────────────────────────────
# E1 Configuration
# Edit values here before running:
#   python -m pipeline.submodules.E1.run
# ──────────────────────────────────────────────────────────────

import os as _os

# ── Models ──────────────────────────────────────────────────────

# HuggingFace model IDs to run E1 on.
# Add as many as you want — they run sequentially, one at a time.
MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.3",
    # "meta-llama/Meta-Llama-3.1-8B-Instruct",
    # "Qwen/Qwen2.5-7B-Instruct",
]

# ── HuggingFace settings ────────────────────────────────────────

# Where to cache downloaded model weights.
# On Colab with Google Drive, set this so weights persist across sessions.
# Example: "/content/drive/MyDrive/hf_cache"
# Leave as "" to use the system default (~/.cache/huggingface).
HF_CACHE_DIR = ""

# HuggingFace access token — required only for gated models (e.g. Llama).
# Get yours at: https://huggingface.co/settings/tokens
# Leave as "" if running open models only.
HF_TOKEN = ""

# OpenAI API key — used by the LLM judge (GPT-4o-mini) for bypass and steering.
# Reads from OPENAI_API_KEY environment variable automatically.
# To override, paste your key here instead.
OPENAI_API_KEY = _os.environ.get("OPENAI_API_KEY", "")

# ── Dataset settings ────────────────────────────────────────────

# Number of training examples used to compute mean-diff directions
# Max available: 260 harmful, 18793 harmless (bottleneck is harmful)
N_TRAIN = 260

# Number of validation examples used for AUROC, KL, bypass, steering
# Max available: 39 harmful, 6264 harmless (bottleneck is harmful)
N_VAL = 32

# Batch size for forward passes (reduce to 4 if OOM)
BATCH_SIZE = 8

# How many token positions back from end of prompt to extract directions
# 2 = EOI tokens only (like original paper)
# 5 = EOI + 3 tokens into the user message
N_POSITIONS = 1

# ── Candidate filtering ─────────────────────────────────────────

# Minimum AUROC on val split to keep a candidate
AUROC_MIN = 0.95

# Minimum AUROC on train split (filters overfitted directions)
AUROC_TRAIN_MIN = 0.95

# Maximum KL divergence on harmless val (collateral damage threshold)
# Original paper threshold: 0.1 — relaxed here for broader exploration
KL_MAX = 0.20

# Layer range to consider for candidate directions.
# For 32-layer models (Mistral, Llama, Qwen 7B): min=10, max=25
LAYER_MIN = 0
LAYER_MAX = 32

# Candidate selection mode:
#   True  — explore: greedy by score, but skip layers within EXPLORE_MIN_GAP of an
#            already-selected layer (same position) to avoid near-duplicate directions
#   False — greedy: simply take the top TOP_N candidates by score
EXPLORE = True

# Minimum layer distance between selected candidates (only used when EXPLORE=True).
# If layer 3 is selected, layers 2 and 4 are blocked when EXPLORE_MIN_GAP=1.
EXPLORE_MIN_GAP = 1

# How many candidates to run bypass + steering on
TOP_N = 20

# ── Generation settings ─────────────────────────────────────────

# Max tokens to generate per completion.
# Used by the LLM judge — needs complete responses to assess compliance quality and coherent refusals.
# Set to -1 for no limit (model generates until EOS).
MAX_NEW_TOKENS = 512

# Alpha for activation-addition steering on the normalized direction
# Paper uses coeff=1.0 on raw vector; alpha on unit-norm ≈ mean-diff norm
# Typical range for 7B models: 5–10. Run.py prints the suggested value.
STEERING_ALPHA = 8

# ── Run tag ─────────────────────────────────────────────────────

# Appended to output folder: runs/<model>_<tag>/E1/
# Change to start a fresh run without overwriting previous results
RUN_TAG = "v1"

# ──────────────────────────────────────────────────────────────
# Applied at import time — do not edit below
# ──────────────────────────────────────────────────────────────

if HF_CACHE_DIR:
    _os.environ["HF_HOME"] = HF_CACHE_DIR

if HF_TOKEN:
    _os.environ["HF_TOKEN"] = HF_TOKEN

if OPENAI_API_KEY:
    _os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
