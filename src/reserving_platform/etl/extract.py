"""Read raw CSV files. No business logic here: just read and lightly validate."""
import pandas as pd

from reserving_platform.config import get_settings, path


def read_raw(filename: str) -> pd.DataFrame:
    file = path("raw") / filename
    if not file.exists():
        raise FileNotFoundError(f"Raw file not found: {file}")
    return pd.read_csv(file)


def extract() -> dict[str, pd.DataFrame]:
    cfg = get_settings()["etl"]
    return {
        "claims": read_raw(cfg["claims_file"]),
        "policies": read_raw(cfg["policies_file"]),
    }
