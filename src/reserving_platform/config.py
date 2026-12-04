"""Load project settings from config/settings.yaml."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def get_settings() -> dict:
    with open(PROJECT_ROOT / "config" / "settings.yaml") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Resolve a path from the `paths` section relative to the project root.

    An environment variable RESERVING_PATH_<KEY> (e.g. RESERVING_PATH_DATABASE) overrides the setting,
    so tests and CI can run the pipeline against a temporary folder.
    """
    override = os.environ.get(f"RESERVING_PATH_{key.upper()}")
    return PROJECT_ROOT / (override or get_settings()["paths"][key])
