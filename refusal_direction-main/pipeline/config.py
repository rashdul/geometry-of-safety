
import os

from dataclasses import dataclass, field


@dataclass
class Config:
    model_path: str

    # ── Dataset ──────────────────────────────────────────────────────────────
    n_train: int = 140         # examples used to compute mean-diff directions
                               # last 20% of train is held out for AUROC scoring (never used elsewhere)
    n_val: int = 36             # examples used for KL, bypass, steering (never seen by AUROC)
    batch_size: int = 8        # forward-pass batch size (reduce to 2 if OOM on KL)
    n_positions: int = 15       # token positions back from end-of-instruction

    # ── Candidate filters ────────────────────────────────────────────────────
    auroc_min: float = 0.95     # minimum AUROC on val to keep a candidate
    auroc_train_min: float = 0.95
    kl_max: float = 0.20        # maximum KL divergence (collateral damage)
    layer_min: int = 5
    layer_max: int = 32

    # ── Candidate selection ──────────────────────────────────────────────────
    explore: bool = True        # space candidates across layers (vs greedy top-N)
    explore_min_gap: int = 1    # minimum layer distance between selected candidates
    top_n: int = 20             # number of candidates to run bypass + steering on

    # ── Generation ───────────────────────────────────────────────────────────
    max_new_tokens: int = 512
    steering_alpha: float = 5.0     # scale factor on raw mean-diff direction (alpha=5 gives coherent refusal)

    # ── Run ──────────────────────────────────────────────────────────────────
    run_tag: str = ""         # appended to output folder; change to start a fresh run

    # ─────────────────────────────────────────────────────────────────────────

    @property
    def model_alias(self) -> str:
        return os.path.basename(self.model_path.rstrip("/"))

    def artifact_path(self) -> str:
        """Output directory for this run: pipeline/runs/<alias>_<tag>/"""
        name = f"{self.model_alias}_{self.run_tag}" if self.run_tag else self.model_alias
        return os.path.join(os.path.dirname(os.path.realpath(__file__)), "runs", name)

    def model_dir(self) -> str:
        """Model-level data directory (no run tag): pipeline/runs/<alias>/"""
        return os.path.join(os.path.dirname(os.path.realpath(__file__)), "runs", self.model_alias)


# ── Credentials ──────────────────────────────────────────────────────────────
# HuggingFace cache dir — set to a persistent path on Colab/remote machines.
# Leave as "" to use the system default (~/.cache/huggingface).
HF_CACHE_DIR = ""

# HuggingFace token — required only for gated models (e.g. Llama).
HF_TOKEN = ""

# OpenAI API key — used by the LLM judge (GPT-4o-mini).
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# ── Applied at import time ────────────────────────────────────────────────────
if HF_CACHE_DIR:
    os.environ["HF_HOME"] = HF_CACHE_DIR
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
if OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
