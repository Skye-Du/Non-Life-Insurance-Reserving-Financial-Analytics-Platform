"""Load project settings from config/settings.yaml."""
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def get_settings() -> dict:
    with open(PROJECT_ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Resolve a path from the `paths` section relative to the project root."""
    return PROJECT_ROOT / get_settings()["paths"][key]
