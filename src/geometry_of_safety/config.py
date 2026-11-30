"""Load the YAML configs in configs/.

Paths resolve relative to the repository, so the package must run from a source
checkout: an editable install, or ``src`` on ``sys.path``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError(f"{path} does not contain a YAML mapping")
    return config


def load_defaults() -> dict[str, Any]:
    return _load(CONFIG_DIR / "defaults.yaml")


def model_names() -> list[str]:
    return sorted(path.stem for path in (CONFIG_DIR / "models").glob("*.yaml"))


def load_model_config(name: str) -> dict[str, Any]:
    if name not in model_names():
        raise ValueError(f"Unknown model {name!r}. Available: {', '.join(model_names())}")
    return _load(CONFIG_DIR / "models" / f"{name}.yaml")


def load_experiment_config(name: str) -> dict[str, Any]:
    return _load(CONFIG_DIR / "experiments" / f"{name}.yaml")
