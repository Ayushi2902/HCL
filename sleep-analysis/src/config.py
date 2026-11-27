"""Configuration loading and path helpers."""
from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration, returning an empty mapping if it is empty."""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    return config
